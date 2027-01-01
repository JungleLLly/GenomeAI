from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULTS = {
    "rna": {
        "entity_key": "transcript_id",
        "train": "data/processed/rna/train.jsonl",
        "validation": "data/processed/rna/full/validation.jsonl",
        "test": "data/processed/rna/full/test.jsonl",
        "alphabet": set("ACGUN"),
    },
    "protein": {
        "entity_key": "protein_id",
        "train": "data/processed/protein/train.jsonl",
        "validation": "data/processed/protein/full/validation.jsonl",
        "test": "data/processed/protein/full/test.jsonl",
        "alphabet": set("ACDEFGHIKLMNPQRSTVWYBZJXUO"),
    },
}
SPLITS = ("train", "validation", "test")
MAX_SAMPLES = 20


def stable_split(identifier: str, seed: int = 42) -> str:
    digest = hashlib.sha256(f"{seed}:{identifier}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / (1 << 64)
    if value < 0.80:
        return "train"
    if value < 0.90:
        return "validation"
    return "test"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sample(bucket: list[str], value: str) -> None:
    if len(bucket) < MAX_SAMPLES:
        bucket.append(value)


def audit_file(
    path: Path,
    split: str,
    modality: str,
    entity_key: str,
    seed: int = 42,
) -> dict[str, Any]:
    errors: list[str] = []
    samples: list[str] = []
    entities: set[str] = set()
    sequence_hashes: set[str] = set()
    windows: set[tuple[str, int, int]] = set()
    duplicate_windows = 0
    rows = 0
    blank_lines = 0
    malformed_json = 0
    alphabet = DEFAULTS[modality]["alphabet"]
    expected_label_counts: Counter[str] = Counter()
    sequence_hash_mismatches = 0

    if not path.is_file():
        return {
            "path": str(path),
            "exists": False,
            "rows": 0,
            "entity_count": 0,
            "unique_sequence_hashes": 0,
            "duplicate_entity_windows": 0,
            "blank_lines": 0,
            "malformed_json": 0,
            "sequence_hash_mismatches": 0,
            "errors": [f"Missing input file: {path}"],
            "error_samples": [f"Missing input file: {path}"],
            "error_count": 1,
            "_entities": set(),
            "_sequence_hashes": set(),
        }

    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                blank_lines += 1
                errors.append(f"{path}:{line_number}: blank line")
                _sample(samples, f"line {line_number}: blank line")
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                malformed_json += 1
                errors.append(f"{path}:{line_number}: invalid JSON ({exc.msg})")
                _sample(samples, f"line {line_number}: invalid JSON")
                continue

            rows += 1
            if not isinstance(record, dict):
                errors.append(f"{path}:{line_number}: record must be a JSON object")
                _sample(samples, f"line {line_number}: non-object record")
                continue

            identifier = record.get(entity_key)
            if not isinstance(identifier, str) or not identifier.strip():
                errors.append(f"{path}:{line_number}: missing/invalid {entity_key}")
                _sample(samples, f"line {line_number}: invalid {entity_key}")
                continue
            entities.add(identifier)

            actual_split = record.get("split")
            if actual_split != split:
                errors.append(
                    f"{path}:{line_number}: split label {actual_split!r}, expected {split!r}"
                )
                _sample(samples, f"line {line_number}: wrong split label")
            expected = stable_split(identifier, seed)
            expected_label_counts[expected] += 1
            if expected != split:
                errors.append(
                    f"{path}:{line_number}: entity {identifier!r} hashes to {expected}, not {split}"
                )
                _sample(samples, f"line {line_number}: stable split mismatch")

            sequence = record.get("sequence")
            if not isinstance(sequence, str) or not sequence:
                errors.append(f"{path}:{line_number}: sequence must be a non-empty string")
                _sample(samples, f"line {line_number}: invalid sequence")
                continue
            if not sequence.isascii():
                errors.append(f"{path}:{line_number}: sequence contains non-ASCII characters")
                _sample(samples, f"line {line_number}: non-ASCII sequence")
            invalid_symbols = sorted(set(sequence) - alphabet)
            if invalid_symbols:
                errors.append(
                    f"{path}:{line_number}: invalid {modality} symbols {invalid_symbols!r}"
                )
                _sample(samples, f"line {line_number}: invalid sequence alphabet")

            start = record.get("start")
            end = record.get("end")
            length = record.get("length")
            valid_ints = all(
                isinstance(value, int) and not isinstance(value, bool)
                for value in (start, end, length)
            )
            if not valid_ints:
                errors.append(f"{path}:{line_number}: start/end/length must be integers")
                _sample(samples, f"line {line_number}: invalid coordinates")
            else:
                if start < 0 or end <= start:
                    errors.append(f"{path}:{line_number}: invalid coordinate interval [{start}, {end})")
                    _sample(samples, f"line {line_number}: invalid coordinate interval")
                if length != end - start or length != len(sequence):
                    errors.append(
                        f"{path}:{line_number}: length mismatch (field={length}, interval={end-start}, sequence={len(sequence)})"
                    )
                    _sample(samples, f"line {line_number}: length mismatch")
                key = (identifier, start, end)
                if key in windows:
                    duplicate_windows += 1
                    errors.append(
                        f"{path}:{line_number}: duplicate entity-window {identifier!r} [{start}, {end})"
                    )
                    _sample(samples, f"line {line_number}: duplicate entity-window")
                else:
                    windows.add(key)

            actual_hash = hashlib.sha256(sequence.encode("ascii", errors="replace")).hexdigest()
            stored_hash = record.get("sha256")
            if not isinstance(stored_hash, str) or stored_hash.lower() != actual_hash:
                sequence_hash_mismatches += 1
                errors.append(f"{path}:{line_number}: sequence SHA256 mismatch")
                _sample(samples, f"line {line_number}: sequence SHA256 mismatch")
            sequence_hashes.add(actual_hash)

    return {
        "path": str(path),
        "exists": True,
        "size_bytes": path.stat().st_size,
        "file_sha256": sha256_file(path),
        "rows": rows,
        "entity_count": len(entities),
        "unique_sequence_hashes": len(sequence_hashes),
        "duplicate_entity_windows": duplicate_windows,
        "blank_lines": blank_lines,
        "malformed_json": malformed_json,
        "sequence_hash_mismatches": sequence_hash_mismatches,
        "expected_split_rows": dict(expected_label_counts),
        "errors": errors[:MAX_SAMPLES],
        "error_count": len(errors),
        "error_samples": samples,
        "_entities": entities,
        "_sequence_hashes": sequence_hashes,
    }


def audit_modality(
    modality: str,
    paths: dict[str, Path] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    if modality not in DEFAULTS:
        raise ValueError(f"Unsupported modality: {modality}")
    config = DEFAULTS[modality]
    selected = paths or {name: Path(config[name]) for name in SPLITS}
    results = {
        split: audit_file(selected[split], split, modality, config["entity_key"], seed)
        for split in SPLITS
    }

    intersections: dict[str, dict[str, Any]] = {}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = results[left]["_entities"] & results[right]["_entities"]
        intersections[f"{left}__{right}"] = {
            "count": len(overlap),
            "sample": sorted(overlap)[:MAX_SAMPLES],
            "sample_truncated": len(overlap) > MAX_SAMPLES,
        }

    hash_presence: Counter[str] = Counter()
    for split in SPLITS:
        hash_presence.update(results[split]["_sequence_hashes"])
    shared_hashes = {value for value, count in hash_presence.items() if count > 1}

    total_errors = sum(result.get("error_count", len(result["errors"])) for result in results.values())
    missing_files = [split for split, result in results.items() if not result["exists"]]
    entity_leakage = sum(item["count"] for item in intersections.values())
    passed = total_errors == 0 and not missing_files and entity_leakage == 0

    public_results: dict[str, Any] = {}
    for split, result in results.items():
        public_results[split] = {key: value for key, value in result.items() if not key.startswith("_")}

    return {
        "schema_version": 1,
        "modality": modality,
        "seed": seed,
        "split_policy": "sha256(seed:entity_id), first 64 digest bits, 80/10/10",
        "status": "PASS" if passed else "FAIL",
        "summary": {
            "rows": sum(item["rows"] for item in results.values()),
            "entities_by_split": {split: item["entity_count"] for split, item in results.items()},
            "windows_by_split": {split: item["rows"] for split, item in results.items()},
            "error_count": total_errors,
            "entity_leakage_count": entity_leakage,
            "identical_sequence_hashes_shared_across_splits": len(shared_hashes),
        },
        "entity_intersections": intersections,
        "cross_split_sequence_content": {
            "shared_unique_sha256_count": len(shared_hashes),
            "interpretation": (
                "Reported for investigation only. Identical sequence content across distinct "
                "accessions is not automatically entity leakage and does not fail this audit."
            ),
        },
        "splits": public_results,
        "scope_note": (
            "This audit validates current file contents and split isolation. It cannot prove "
            "that Train bytes are unchanged from a historical pre-recovery baseline unless "
            "such a baseline checksum is independently supplied."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only integrity and split-isolation audit for recovered RNA/protein JSONL."
    )
    parser.add_argument("--modality", choices=tuple(DEFAULTS), required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--report",
        type=Path,
        help="Optional JSON report path. Dataset JSONL inputs are never modified.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    defaults = DEFAULTS[args.modality]
    paths = {
        "train": args.train or Path(defaults["train"]),
        "validation": args.validation or Path(defaults["validation"]),
        "test": args.test or Path(defaults["test"]),
    }
    report = audit_modality(args.modality, paths, args.seed)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")
        print(f"\nReport written: {args.report}")
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
