from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any


C1_RANGE = range(0x80, 0xA0)
REPLACEMENT_CHARACTER = "\ufffd"


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _contains_suspicious_text(value: Any) -> bool:
    if isinstance(value, str):
        return any(ord(char) in C1_RANGE or char == REPLACEMENT_CHARACTER for char in value)
    if isinstance(value, dict):
        return any(_contains_suspicious_text(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_suspicious_text(item) for item in value)
    return False


def _load_conflict_lines(audit: dict[str, Any]) -> dict[int, tuple[str, str]]:
    conflicts = audit.get("conflicts")
    if not isinstance(conflicts, list):
        raise ValueError("Duplicate audit must contain a conflicts list")
    excluded: dict[int, tuple[str, str]] = {}
    for group in conflicts:
        if not isinstance(group, dict):
            raise ValueError("Each duplicate conflict must be an object")
        pmid = str(group.get("pmid", "")).strip()
        lines, hashes = group.get("source_lines"), group.get("record_sha256")
        if not pmid or not isinstance(lines, list) or not isinstance(hashes, list):
            raise ValueError("Each conflict must contain pmid, source_lines, and record_sha256")
        if len(lines) != len(hashes):
            raise ValueError(f"PMID {pmid}: source line/hash count mismatch")
        for line_number, record_hash in zip(lines, hashes):
            if not isinstance(line_number, int) or line_number < 1:
                raise ValueError(f"PMID {pmid}: invalid source line {line_number!r}")
            if not isinstance(record_hash, str) or len(record_hash) != 64:
                raise ValueError(f"PMID {pmid}, line {line_number}: invalid record SHA-256")
            if line_number in excluded:
                raise ValueError(f"Duplicate audit repeats conflict source line {line_number}")
            excluded[line_number] = (pmid, record_hash)
    return excluded


def prepare_training_data(
    input_path: Path, duplicate_audit_path: Path, output_path: Path, audit_output_path: Path
) -> dict[str, Any]:
    input_path = input_path.expanduser().resolve()
    duplicate_audit_path = duplicate_audit_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    audit_output_path = audit_output_path.expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if not duplicate_audit_path.is_file():
        raise FileNotFoundError(duplicate_audit_path)
    if len({input_path, duplicate_audit_path, output_path, audit_output_path}) != 4:
        raise ValueError("Input, duplicate audit, training output, and audit output must differ")
    if output_path.exists() or audit_output_path.exists():
        raise FileExistsError("An output exists; choose new paths instead of overwriting")

    duplicate_audit = json.loads(duplicate_audit_path.read_text(encoding="utf-8"))
    actual_hash = _sha256_file(input_path)
    if duplicate_audit.get("source_sha256") != actual_hash:
        raise ValueError(
            "Source SHA-256 does not match duplicate audit: "
            f"expected={duplicate_audit.get('source_sha256')!r}, actual={actual_hash}"
        )
    conflict_lines = _load_conflict_lines(duplicate_audit)

    retained: list[dict[str, Any]] = []
    seen_pmids: set[str] = set()
    exclusion_counts: Counter[str] = Counter()
    conflict_lines_seen: set[int] = set()
    total_records = 0

    with input_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{input_path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{input_path}:{line_number}: each row must be a JSON object")
            total_records += 1

            conflict = conflict_lines.get(line_number)
            if conflict is not None:
                expected_pmid, expected_record_hash = conflict
                actual_record_hash = hashlib.sha256(_canonical_json(row).encode("utf-8")).hexdigest()
                actual_pmid = str(row.get("pmid", "")).strip()
                if actual_pmid != expected_pmid:
                    raise ValueError(
                        f"{input_path}:{line_number}: conflict PMID mismatch "
                        f"(expected {expected_pmid}, got {actual_pmid})"
                    )
                if actual_record_hash != expected_record_hash:
                    raise ValueError(f"{input_path}:{line_number}: conflict record hash mismatch")
                conflict_lines_seen.add(line_number)
                exclusion_counts["content_or_doi_conflict"] += 1
                continue

            pmid_value = row.get("pmid")
            pmid = str(pmid_value).strip() if pmid_value is not None else ""
            if not pmid:
                exclusion_counts["missing_pmid"] += 1
                continue
            if _contains_suspicious_text(row):
                exclusion_counts["c1_or_replacement_character"] += 1
                continue
            if pmid in seen_pmids:
                exclusion_counts["duplicate_pmid"] += 1
                continue
            seen_pmids.add(pmid)
            retained.append(row)

    missing_lines = sorted(set(conflict_lines) - conflict_lines_seen)
    if missing_lines:
        raise ValueError(f"Duplicate audit references missing or blank source lines: {missing_lines[:20]}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit_output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{output_path.name}.", suffix=".tmp", dir=str(output_path.parent))
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
            for row in retained:
                handle.write(_canonical_json(row) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, output_path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    report = {
        "tool": "prepare_pubmed_training_data",
        "version": 1,
        "source": str(input_path),
        "source_sha256": actual_hash,
        "duplicate_audit": str(duplicate_audit_path),
        "duplicate_audit_sha256": _sha256_file(duplicate_audit_path),
        "total_records": total_records,
        "retained_records": len(retained),
        "excluded_records": sum(exclusion_counts.values()),
        "exclusion_counts": dict(sorted(exclusion_counts.items())),
        "output": str(output_path),
        "output_sha256": _sha256_file(output_path),
        "policy": {
            "content_or_doi_conflicts": "exclude every source record listed in duplicate audit conflicts",
            "metadata_only_and_exact_duplicate_pmids": "keep first eligible source occurrence",
            "missing_pmid": "exclude",
            "c1_controls": "exclude records containing U+0080-U+009F in any string field",
            "replacement_character": "exclude records containing U+FFFD in any string field",
            "other_unicode": "preserve without heuristic rewriting",
            "source_mutated": False,
            "first_occurrence_is_authoritative": False,
        },
    }
    audit_output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create conservative PubMed training JSONL without repairing source text.")
    parser.add_argument("--input", type=Path, required=True, help="Normalized UTF-8 PubMed JSONL.")
    parser.add_argument("--duplicate-audit", type=Path, required=True, help="Version 2 duplicate audit JSON.")
    parser.add_argument("--output", type=Path, required=True, help="Training-ready JSONL output.")
    parser.add_argument("--audit-output", type=Path, required=True, help="Training filter audit JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = prepare_training_data(args.input, args.duplicate_audit, args.output, args.audit_output)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2
    print(json.dumps({
        "result": "PASS",
        "total_records": report["total_records"],
        "retained_records": report["retained_records"],
        "excluded_records": report["excluded_records"],
        "exclusion_counts": report["exclusion_counts"],
        "output": report["output"],
        "audit": str(args.audit_output.resolve()),
        "output_sha256": report["output_sha256"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
