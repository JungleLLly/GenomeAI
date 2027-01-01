from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _temp_path(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
    )
    os.close(fd)
    return Path(name)


def audit_and_deduplicate(
    input_path: Path,
    output_path: Path,
    quarantine_path: Path,
    audit_path: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    input_path = input_path.expanduser().resolve()
    paths = [p.expanduser().resolve() for p in (output_path, quarantine_path, audit_path)]
    output_path, quarantine_path, audit_path = paths

    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if len({input_path, *paths}) != 4:
        raise ValueError("Input, output, quarantine, and audit paths must be different")
    if not overwrite and any(path.exists() for path in paths):
        raise FileExistsError("An output exists; choose new paths or pass --overwrite")

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unkeyed: list[dict[str, Any]] = []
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
            for field in ("title", "abstract"):
                if field not in row:
                    raise ValueError(f"{input_path}:{line_number}: missing required field {field!r}")

            total_records += 1
            serialized = _canonical_json(row)
            entry = {
                "line": line_number,
                "record": row,
                "record_sha256": _sha256_text(serialized),
                "_canonical": serialized,
            }
            pmid_value = row.get("pmid")
            pmid = str(pmid_value).strip() if pmid_value is not None else ""
            if pmid:
                groups[pmid].append(entry)
            else:
                unkeyed.append(entry)

    retained: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    identical_duplicates = 0

    for pmid, entries in groups.items():
        variants = {entry["_canonical"] for entry in entries}
        if len(variants) == 1:
            retained.append(entries[0])
            identical_duplicates += len(entries) - 1
        else:
            conflicts.append({
                "pmid": pmid,
                "record_count": len(entries),
                "source_lines": [entry["line"] for entry in entries],
                "record_sha256": [entry["record_sha256"] for entry in entries],
                "reason": "same PMID has non-identical source records; no version selected",
            })
            for entry in entries:
                quarantined.append({
                    "pmid": pmid,
                    "source_line": entry["line"],
                    "record_sha256": entry["record_sha256"],
                    "reason": "conflicting_duplicate_pmid",
                    "record": entry["record"],
                })

    retained.extend(unkeyed)
    retained.sort(key=lambda entry: entry["line"])
    quarantined.sort(key=lambda entry: entry["source_line"])

    output_tmp = _temp_path(output_path)
    quarantine_tmp = _temp_path(quarantine_path)
    audit_tmp = _temp_path(audit_path)
    try:
        with output_tmp.open("w", encoding="utf-8", newline="\n") as handle:
            for entry in retained:
                handle.write(_canonical_json(entry["record"]) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

        with quarantine_tmp.open("w", encoding="utf-8", newline="\n") as handle:
            for entry in quarantined:
                handle.write(_canonical_json(entry) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

        audit = {
            "tool": "audit_pubmed_duplicates",
            "version": 1,
            "source": str(input_path),
            "source_sha256": _sha256_file(input_path),
            "total_records": total_records,
            "retained_records": len(retained),
            "identical_duplicate_records_removed": identical_duplicates,
            "conflicting_pmid_groups": len(conflicts),
            "quarantined_records": len(quarantined),
            "records_without_pmid_retained": len(unkeyed),
            "output": str(output_path),
            "quarantine": str(quarantine_path),
            "conflicts": conflicts,
            "policy": {
                "identical_records": "retain first occurrence; count remaining identical copies",
                "conflicting_pmid": "quarantine every occurrence; do not select a version",
                "missing_pmid": "retain each record; do not infer an identifier",
                "source_mutated": False,
            },
        }
        audit_tmp.write_text(
            json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(output_tmp, output_path)
        os.replace(quarantine_tmp, quarantine_path)
        os.replace(audit_tmp, audit_path)
        return audit
    except Exception:
        output_tmp.unlink(missing_ok=True)
        quarantine_tmp.unlink(missing_ok=True)
        audit_tmp.unlink(missing_ok=True)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit duplicate PubMed PMIDs, deduplicate exact copies, and quarantine conflicts."
    )
    parser.add_argument("--input", type=Path, required=True, help="Normalized UTF-8 PubMed JSONL.")
    parser.add_argument("--output", type=Path, required=True, help="Retained PubMed JSONL.")
    parser.add_argument("--quarantine-output", type=Path, required=True, help="Conflicting records JSONL.")
    parser.add_argument("--audit-output", type=Path, required=True, help="Duplicate audit JSON.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing outputs.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = audit_and_deduplicate(
            args.input, args.output, args.quarantine_output, args.audit_output,
            overwrite=args.overwrite,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    print(json.dumps({
        "result": "PASS",
        "total_records": report["total_records"],
        "retained_records": report["retained_records"],
        "identical_duplicate_records_removed": report["identical_duplicate_records_removed"],
        "conflicting_pmid_groups": report["conflicting_pmid_groups"],
        "quarantined_records": report["quarantined_records"],
        "output": report["output"],
        "quarantine": report["quarantine"],
        "audit": str(args.audit_output.resolve()),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
