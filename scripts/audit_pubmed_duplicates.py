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
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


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
    fd, name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent))
    os.close(fd)
    return Path(name)


def _doi_value(record: dict[str, Any]) -> str:
    value = record.get("doi")
    if value is None:
        return ""
    return str(value).strip().lower()


def audit_and_deduplicate(
    input_path: Path,
    output_path: Path,
    quarantine_path: Path,
    audit_path: Path,
    *,
    metadata_path: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    input_path = input_path.expanduser().resolve()
    if metadata_path is None:
        metadata_path = output_path.with_name(output_path.stem + ".metadata_variants.jsonl")
    paths = [p.expanduser().resolve() for p in (output_path, quarantine_path, audit_path, metadata_path)]
    output_path, quarantine_path, audit_path, metadata_path = paths

    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if len({input_path, *paths}) != 5:
        raise ValueError("Input, retained, quarantine, metadata, and audit paths must be different")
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
    metadata_variants: list[dict[str, Any]] = []
    conflict_groups: list[dict[str, Any]] = []
    metadata_groups: list[dict[str, Any]] = []
    exact_duplicate_records_removed = 0
    metadata_only_groups = 0
    content_conflict_groups = 0
    doi_conflict_groups = 0
    same_title_different_abstract_groups = 0
    different_title_groups = 0

    for pmid, entries in groups.items():
        if len(entries) == 1:
            retained.append(entries[0])
            continue

        content_variants = {
            (entry["record"].get("title"), entry["record"].get("abstract"))
            for entry in entries
        }
        doi_values = sorted({value for value in (_doi_value(e["record"]) for e in entries) if value})

        has_doi_conflict = len(doi_values) > 1
        has_content_conflict = len(content_variants) > 1
        title_variant_count = len({e["record"].get("title") for e in entries})
        abstract_variant_count = len({e["record"].get("abstract") for e in entries})
        if has_doi_conflict:
            doi_conflict_groups += 1
        if has_content_conflict:
            content_conflict_groups += 1
            if title_variant_count == 1:
                same_title_different_abstract_groups += 1
            else:
                different_title_groups += 1
        reason = None
        if has_doi_conflict and has_content_conflict:
            reason = "both_content_and_doi_conflict"
        elif has_doi_conflict:
            reason = "multiple_distinct_doi_values"
        elif has_content_conflict:
            reason = "same_pmid_has_different_title_or_abstract"

        if reason:
            conflict = {
                "pmid": pmid,
                "record_count": len(entries),
                "source_lines": [e["line"] for e in entries],
                "record_sha256": [e["record_sha256"] for e in entries],
                "doi_values": doi_values,
                "title_variants": title_variant_count,
                "abstract_variants": abstract_variant_count,
                "has_content_conflict": has_content_conflict,
                "has_doi_conflict": has_doi_conflict,
                "reason": reason,
            }
            conflict_groups.append(conflict)
            for entry in entries:
                quarantined.append({
                    "pmid": pmid,
                    "source_line": entry["line"],
                    "record_sha256": entry["record_sha256"],
                    "reason": reason,
                    "record": entry["record"],
                })
            continue

        # Same exact title/abstract and no DOI disagreement. Keep the first source
        # occurrence as a deterministic conversion candidate, but preserve every
        # metadata variant (including the candidate) in a separate audit JSONL.
        first = entries[0]
        retained.append(first)
        unique_records = {entry["_canonical"] for entry in entries}
        exact_duplicate_records_removed += len(entries) - len(unique_records)
        if len(unique_records) > 1:
            metadata_only_groups += 1
            group = {
                "pmid": pmid,
                "record_count": len(entries),
                "unique_record_variants": len(unique_records),
                "source_lines": [e["line"] for e in entries],
                "record_sha256": [e["record_sha256"] for e in entries],
                "doi_values": doi_values,
                "policy": "retain_first_source_occurrence_as_candidate; preserve_all_variants",
            }
            metadata_groups.append(group)
            for index, entry in enumerate(entries):
                metadata_variants.append({
                    "pmid": pmid,
                    "source_line": entry["line"],
                    "record_sha256": entry["record_sha256"],
                    "is_retained_candidate": index == 0,
                    "record": entry["record"],
                })
        else:
            exact_duplicate_records_removed += 0

    retained.extend(unkeyed)
    retained.sort(key=lambda entry: entry["line"])
    quarantined.sort(key=lambda entry: entry["source_line"])
    metadata_variants.sort(key=lambda entry: entry["source_line"])

    destinations = [output_path, quarantine_path, metadata_path, audit_path]
    temps = [_temp_path(path) for path in destinations]
    output_tmp, quarantine_tmp, metadata_tmp, audit_tmp = temps
    try:
        for temp_path, entries, record_key in (
            (output_tmp, retained, "record"),
            (quarantine_tmp, quarantined, None),
            (metadata_tmp, metadata_variants, None),
        ):
            with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
                for entry in entries:
                    value = entry[record_key] if record_key else entry
                    handle.write(_canonical_json(value) + "\n")
                handle.flush()
                os.fsync(handle.fileno())

        audit = {
            "tool": "audit_pubmed_duplicates",
            "version": 2,
            "source": str(input_path),
            "source_sha256": _sha256_file(input_path),
            "total_records": total_records,
            "retained_records": len(retained),
            "exact_duplicate_records_removed": exact_duplicate_records_removed,
            "metadata_only_duplicate_groups": metadata_only_groups,
            "metadata_variant_records_preserved": len(metadata_variants),
            "content_conflict_groups": content_conflict_groups,
            "same_title_different_abstract_groups": same_title_different_abstract_groups,
            "different_title_groups": different_title_groups,
            "doi_conflict_groups": doi_conflict_groups,
            "quarantined_records": len(quarantined),
            "records_without_pmid_retained": len(unkeyed),
            "output": str(output_path),
            "quarantine": str(quarantine_path),
            "metadata_variants": str(metadata_path),
            "conflicts": conflict_groups,
            "metadata_groups": metadata_groups,
            "policy": {
                "identity_key": "PMID",
                "content_identity": "exact title and abstract strings",
                "exact_duplicates": "retain first occurrence; count additional identical full-record copies",
                "metadata_only": "retain first source occurrence as a deterministic candidate; preserve every full record variant in metadata JSONL",
                "multiple_dois": "quarantine every record in the PMID group",
                "different_title_or_abstract": "quarantine every record in the PMID group",
                "missing_pmid": "retain each record independently; do not infer an identifier",
                "source_mutated": False,
                "first_occurrence_is_authoritative": False,
            },
        }
        audit_tmp.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for temp_path, destination in zip(temps, destinations):
            os.replace(temp_path, destination)
        return audit
    except Exception:
        for temp_path in temps:
            temp_path.unlink(missing_ok=True)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Classify duplicate PubMed PMIDs, preserve metadata variants, and quarantine content/DOI conflicts."
    )
    parser.add_argument("--input", type=Path, required=True, help="Normalized UTF-8 PubMed JSONL.")
    parser.add_argument("--output", type=Path, required=True, help="Retained candidate PubMed JSONL.")
    parser.add_argument("--quarantine-output", type=Path, required=True, help="Content/DOI conflict JSONL.")
    parser.add_argument("--metadata-output", type=Path, help="All metadata variants for metadata-only PMID groups.")
    parser.add_argument("--audit-output", type=Path, required=True, help="Duplicate audit JSON.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing outputs.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = audit_and_deduplicate(
            args.input, args.output, args.quarantine_output, args.audit_output,
            metadata_path=args.metadata_output, overwrite=args.overwrite,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    print(json.dumps({
        "result": "PASS",
        "total_records": report["total_records"],
        "retained_records": report["retained_records"],
        "exact_duplicate_records_removed": report["exact_duplicate_records_removed"],
        "metadata_only_duplicate_groups": report["metadata_only_duplicate_groups"],
        "metadata_variant_records_preserved": report["metadata_variant_records_preserved"],
        "content_conflict_groups": report["content_conflict_groups"],
        "same_title_different_abstract_groups": report["same_title_different_abstract_groups"],
        "different_title_groups": report["different_title_groups"],
        "doi_conflict_groups": report["doi_conflict_groups"],
        "quarantined_records": report["quarantined_records"],
        "output": report["output"],
        "quarantine": report["quarantine"],
        "metadata_variants": report["metadata_variants"],
        "audit": str(args.audit_output.resolve()),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
