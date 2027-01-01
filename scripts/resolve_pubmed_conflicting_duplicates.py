from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    )


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_manifest(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise ValueError("resolution manifest must be an object with schema_version=1")
    resolutions = payload.get("resolutions")
    if not isinstance(resolutions, dict):
        raise ValueError("resolution manifest must contain a 'resolutions' object")

    parsed: dict[str, dict[str, str]] = {}
    for pmid, item in resolutions.items():
        if not isinstance(pmid, str) or not pmid.strip() or not isinstance(item, dict):
            raise ValueError("each resolution must map a non-empty PMID string to an object")
        digest = item.get("selected_record_sha256")
        reason = item.get("reason")
        if not isinstance(digest, str) or len(digest) != 64 or any(
            char not in "0123456789abcdef" for char in digest
        ):
            raise ValueError(f"{pmid}: selected_record_sha256 must be a lowercase SHA-256")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"{pmid}: a non-empty resolution reason is required")
        parsed[pmid] = {"selected_record_sha256": digest, "reason": reason.strip()}
    return parsed


def _write_jsonl_temp(destination: Path, rows: Iterable[dict[str, Any]]) -> tuple[Path, int, str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
    )
    temp_path = Path(name)
    count = 0
    digest = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as handle:
            for row in rows:
                line = (_canonical_json(row) + "\n").encode("utf-8", errors="strict")
                handle.write(line)
                digest.update(line)
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
        return temp_path, count, digest.hexdigest()
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _write_json_temp(destination: Path, payload: dict[str, Any]) -> tuple[Path, str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
    )
    temp_path = Path(name)
    try:
        data = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        return temp_path, hashlib.sha256(data).hexdigest()
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def resolve_file(
    input_path: Path,
    output_path: Path,
    quarantine_path: Path,
    report_path: Path,
    *,
    manifest_path: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    input_path = input_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    quarantine_path = quarantine_path.expanduser().resolve()
    report_path = report_path.expanduser().resolve()
    destinations = {output_path, quarantine_path, report_path}
    if len(destinations) != 3 or input_path in destinations:
        raise ValueError("input, output, quarantine, and report paths must all be different")
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if not overwrite:
        existing = [str(path) for path in destinations if path.exists()]
        if existing:
            raise FileExistsError("output exists (use --overwrite): " + ", ".join(existing))

    manifest = _load_manifest(manifest_path)
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    rows_read = 0
    source_digest = _sha256_file(input_path)

    with input_path.open("r", encoding="utf-8", errors="strict") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                raise ValueError(f"{input_path}:{line_number}: blank lines are not allowed")
            try:
                row = json.loads(raw, object_pairs_hook=_reject_duplicate_keys)
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"{input_path}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{input_path}:{line_number}: JSON root must be an object")
            pmid_value = row.get("pmid")
            pmid = str(pmid_value).strip() if pmid_value is not None else ""
            if not pmid:
                raise ValueError(f"{input_path}:{line_number}: missing or empty PMID")
            record_hash = _sha256_bytes(_canonical_json(row).encode("utf-8"))
            groups[pmid].append({
                "line_number": line_number,
                "record_sha256": record_hash,
                "record": row,
            })
            rows_read += 1

    unknown_manifest_pmids = sorted(set(manifest) - set(groups))
    if unknown_manifest_pmids:
        raise ValueError(
            "resolution manifest contains PMIDs absent from input: "
            + ", ".join(unknown_manifest_pmids[:20])
        )

    selected: dict[int, dict[str, Any]] = {}
    quarantined: list[dict[str, Any]] = []
    identical_duplicates = 0
    conflicting_groups: list[dict[str, Any]] = []
    resolved_groups = 0
    unresolved_groups = 0

    for pmid, items in groups.items():
        by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for item in items:
            by_hash[item["record_sha256"]].append(item)

        if len(by_hash) == 1:
            copies = next(iter(by_hash.values()))
            selected[copies[0]["line_number"]] = copies[0]["record"]
            for duplicate in copies[1:]:
                identical_duplicates += 1
                quarantined.append({
                    "pmid": pmid,
                    "line_number": duplicate["line_number"],
                    "record_sha256": duplicate["record_sha256"],
                    "reason": "duplicate_identical_record",
                    "record": duplicate["record"],
                })
            continue

        resolution = manifest.get(pmid)
        selected_hash = resolution["selected_record_sha256"] if resolution else None
        available_hashes = set(by_hash)
        if selected_hash is not None and selected_hash not in available_hashes:
            raise ValueError(
                f"{pmid}: selected_record_sha256 is not present in source records"
            )

        chosen_line: int | None = None
        if selected_hash is not None:
            chosen_copies = by_hash[selected_hash]
            chosen_line = chosen_copies[0]["line_number"]
            selected[chosen_line] = chosen_copies[0]["record"]
            resolved_groups += 1
            for duplicate in chosen_copies[1:]:
                quarantined.append({
                    "pmid": pmid,
                    "line_number": duplicate["line_number"],
                    "record_sha256": duplicate["record_sha256"],
                    "reason": "duplicate_identical_selected_record",
                    "record": duplicate["record"],
                })
        else:
            unresolved_groups += 1

        variants = []
        for digest, copies in sorted(by_hash.items()):
            variants.append({
                "record_sha256": digest,
                "line_numbers": [item["line_number"] for item in copies],
                "occurrences": len(copies),
            })
            for item in copies:
                if selected_hash is not None and digest == selected_hash and item["line_number"] == chosen_line:
                    continue
                reason = (
                    "not_selected_by_resolution_manifest"
                    if selected_hash is not None
                    else "unresolved_conflicting_pmid"
                )
                quarantined.append({
                    "pmid": pmid,
                    "line_number": item["line_number"],
                    "record_sha256": digest,
                    "reason": reason,
                    "record": item["record"],
                })

        conflicting_groups.append({
            "pmid": pmid,
            "variant_count": len(by_hash),
            "variants": variants,
            "resolution": (
                {
                    "status": "resolved",
                    "selected_record_sha256": selected_hash,
                    "selected_line_number": chosen_line,
                    "reason": resolution["reason"],
                }
                if resolution else {"status": "unresolved"}
            ),
        })

    unused_manifest_pmids = sorted(set(manifest) - {item["pmid"] for item in conflicting_groups})
    if unused_manifest_pmids:
        raise ValueError(
            "resolution manifest includes PMIDs without conflicting variants: "
            + ", ".join(unused_manifest_pmids[:20])
        )

    resolved_rows = (selected[line] for line in sorted(selected))
    quarantine_rows = iter(sorted(
        quarantined, key=lambda item: (item["line_number"], item["pmid"])
    ))
    output_temp: Path | None = None
    quarantine_temp: Path | None = None
    report_temp: Path | None = None
    try:
        output_temp, output_count, output_digest = _write_jsonl_temp(output_path, resolved_rows)
        quarantine_temp, quarantine_count, quarantine_digest = _write_jsonl_temp(
            quarantine_path, quarantine_rows
        )
        report = {
            "schema_version": 1,
            "status": "PASS" if unresolved_groups == 0 else "REVIEW",
            "policy": {
                "identity_key": "stringified PMID",
                "record_fingerprint": "SHA-256 of canonical full JSON object",
                "identical_duplicates": "keep first occurrence; quarantine later copies",
                "conflicting_duplicates_without_manifest": "quarantine every variant; keep none",
                "conflicting_duplicates_with_manifest": (
                    "keep exactly the selected fingerprint's first occurrence; quarantine all others"
                ),
                "automatic_content_repair": False,
                "source_mutation": False,
            },
            "source": {
                "path": str(input_path),
                "sha256": source_digest,
                "rows_read": rows_read,
            },
            "outputs": {
                "resolved": {
                    "path": str(output_path), "rows_written": output_count,
                    "sha256": output_digest,
                },
                "quarantine": {
                    "path": str(quarantine_path), "rows_written": quarantine_count,
                    "sha256": quarantine_digest,
                },
            },
            "summary": {
                "unique_pmids": len(groups),
                "identical_duplicate_rows": identical_duplicates,
                "conflicting_pmid_groups": len(conflicting_groups),
                "resolved_conflicting_groups": resolved_groups,
                "unresolved_conflicting_groups": unresolved_groups,
                "resolved_rows": output_count,
                "quarantined_rows": quarantine_count,
            },
            "conflicts": conflicting_groups,
            "resolution_manifest": str(manifest_path.resolve()) if manifest_path else None,
        }
        report_temp, _ = _write_json_temp(report_path, report)

        # All artifacts are fully staged before destinations are replaced.
        os.replace(output_temp, output_path)
        output_temp = None
        os.replace(quarantine_temp, quarantine_path)
        quarantine_temp = None
        os.replace(report_temp, report_path)
        report_temp = None
        return report
    finally:
        for temp_path in (output_temp, quarantine_temp, report_temp):
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Resolve duplicate PubMed PMID records conservatively. Conflicting variants "
            "are quarantined unless an explicit SHA-256 resolution manifest selects one."
        )
    )
    parser.add_argument("--input", type=Path, required=True, help="Normalized UTF-8 PubMed JSONL.")
    parser.add_argument("--output", type=Path, required=True, help="Resolved PubMed JSONL.")
    parser.add_argument("--quarantine-output", type=Path, required=True, help="Quarantined records JSONL.")
    parser.add_argument("--report", type=Path, required=True, help="Resolution audit report JSON.")
    parser.add_argument(
        "--resolution-manifest", type=Path,
        help="Optional reviewed JSON manifest selecting one exact record fingerprint per conflicting PMID.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing outputs.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = resolve_file(
            args.input, args.output, args.quarantine_output, args.report,
            manifest_path=args.resolution_manifest, overwrite=args.overwrite,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2

    print(json.dumps(report["summary"] | {
        "status": report["status"],
        "resolved_output": report["outputs"]["resolved"]["path"],
        "quarantine_output": report["outputs"]["quarantine"]["path"],
        "report": str(args.report.resolve()),
    }, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
