from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator


MODALITIES = ("dna", "rna", "protein", "text")
SEQUENCE_ALPHABETS = {
    "dna": set("ACGTN"),
    "rna": set("ACGUN"),
    "protein": set("ACDEFGHIKLMNPQRSTVWYBZJXUO"),
}
VALID_SPLITS = {"train", "validation", "test"}
MAX_ISSUE_SAMPLES = 50


def _iter_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any] | None, str | None]]:
    """Yield parsed rows and per-line parse errors without aborting the audit."""
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                value = json.loads(raw)
            except json.JSONDecodeError as exc:
                yield line_number, None, f"invalid_json:{exc.msg}"
                continue
            if not isinstance(value, dict):
                yield line_number, None, "row_must_be_json_object"
                continue
            yield line_number, value, None


def _percentile(sorted_values: list[int], fraction: float) -> int | None:
    if not sorted_values:
        return None
    index = max(0, min(len(sorted_values) - 1, math.ceil(fraction * len(sorted_values)) - 1))
    return sorted_values[index]


def _length_summary(values: list[int]) -> dict[str, int | None]:
    ordered = sorted(values)
    return {
        "min": ordered[0] if ordered else None,
        "p50": _percentile(ordered, 0.50),
        "p90": _percentile(ordered, 0.90),
        "p95": _percentile(ordered, 0.95),
        "p99": _percentile(ordered, 0.99),
        "max": ordered[-1] if ordered else None,
    }


def _is_valid_split(value: Any) -> bool:
    """Return whether a split value is a supported string label."""
    return isinstance(value, str) and value in VALID_SPLITS


def _validate_common(record: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    record_id = record.get("record_id")
    if not isinstance(record_id, str) or not record_id.strip():
        errors.append("invalid_record_id")
    split = record.get("split")
    if not _is_valid_split(split):
        errors.append(f"invalid_split:{split!r}")
    return errors


def _validate_sequence(record: dict[str, Any], modality: str) -> tuple[list[str], int]:
    errors = _validate_common(record)
    required = {"modality", "entity", "sequence", "sequence_metadata"}
    missing = sorted(required - record.keys())
    if missing:
        errors.append(f"missing_fields:{','.join(missing)}")
        return errors, 0

    if record.get("modality") != modality:
        errors.append(f"modality_mismatch:{record.get('modality')!r}")

    entity = record.get("entity")
    if not isinstance(entity, dict):
        errors.append("invalid_entity")
    elif not isinstance(entity.get("entity_id"), str) or not entity["entity_id"].strip():
        errors.append("missing_entity_id")

    sequence = record.get("sequence")
    if not isinstance(sequence, str) or not sequence:
        errors.append("empty_or_non_string_sequence")
        return errors, 0

    length = len(sequence)
    metadata = record.get("sequence_metadata")
    if not isinstance(metadata, dict):
        errors.append("invalid_sequence_metadata")
    else:
        if metadata.get("length") != length:
            errors.append("sequence_length_mismatch")
        digest = metadata.get("sha256")
        if digest is not None:
            actual = hashlib.sha256(sequence.encode("utf-8")).hexdigest()
            if digest != actual:
                errors.append("sequence_sha256_mismatch")
        for key in ("valid_fraction", "gc_fraction", "n_fraction"):
            value = metadata.get(key)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1
            ):
                errors.append(f"invalid_{key}")

    invalid_symbols = set(sequence.upper()) - SEQUENCE_ALPHABETS[modality]
    if invalid_symbols:
        errors.append(f"invalid_symbols:{''.join(sorted(invalid_symbols))[:20]}")
    return errors, length


def _validate_text(record: dict[str, Any]) -> tuple[list[str], int]:
    errors = _validate_common(record)
    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        errors.append("empty_or_non_string_text")
        return errors, 0
    return errors, len(text)


def audit_modality(path: Path, modality: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "path": str(path),
        "available": path.is_file(),
        "rows": 0,
        "valid_rows": 0,
        "invalid_rows": 0,
        "split_counts": {split: 0 for split in ("train", "validation", "test", "missing_or_invalid")},
        "length": {},
        "duplicate_record_id_count": 0,
        "duplicate_record_id_samples": [],
        "duplicate_content_count": 0,
        "cross_split_content_duplicate_count": 0,
        "cross_split_content_duplicate_samples": [],
        "lowercase_sequence_rows": 0,
        "issues": [],
    }
    if not path.is_file():
        result["issues"] = [f"file_not_found:{path}"]
        return result

    seen_ids: set[str] = set()
    content_splits: dict[str, set[str]] = defaultdict(set)
    lengths: list[int] = []
    content_first_seen: set[str] = set()
    invalid_examples: list[str] = []

    for line_number, record, parse_error in _iter_jsonl(path):
        result["rows"] += 1
        if parse_error is not None:
            result["invalid_rows"] += 1
            if len(invalid_examples) < MAX_ISSUE_SAMPLES:
                invalid_examples.append(f"line:{line_number}:{parse_error}")
            continue

        assert record is not None
        errors, length = (
            _validate_text(record) if modality == "text"
            else _validate_sequence(record, modality)
        )
        record_id = record.get("record_id")
        if isinstance(record_id, str) and record_id:
            if record_id in seen_ids:
                result["duplicate_record_id_count"] += 1
                samples = result["duplicate_record_id_samples"]
                if len(samples) < MAX_ISSUE_SAMPLES:
                    samples.append(record_id)
            else:
                seen_ids.add(record_id)

        split = record.get("split")
        if _is_valid_split(split):
            result["split_counts"][split] += 1
        else:
            result["split_counts"]["missing_or_invalid"] += 1

        content: str | None = None
        if modality == "text":
            value = record.get("text")
            if isinstance(value, str) and value:
                content = value
        else:
            value = record.get("sequence")
            if isinstance(value, str) and value:
                content = value
                if value != value.upper():
                    result["lowercase_sequence_rows"] += 1

        if content is not None:
            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            content_splits[digest].add(split if _is_valid_split(split) else "missing_or_invalid")
            if digest in content_first_seen:
                result["duplicate_content_count"] += 1
            else:
                content_first_seen.add(digest)

        if errors:
            result["invalid_rows"] += 1
            if len(invalid_examples) < MAX_ISSUE_SAMPLES:
                invalid_examples.append(
                    f"line:{line_number}:record_id={record_id!r}:{'|'.join(errors)}"
                )
        else:
            result["valid_rows"] += 1
            lengths.append(length)

    cross_split = [
        digest for digest, splits in content_splits.items()
        if len(splits) > 1 and "missing_or_invalid" not in splits
    ]
    result["cross_split_content_duplicate_count"] = len(cross_split)
    result["cross_split_content_duplicate_samples"] = cross_split[:MAX_ISSUE_SAMPLES]
    result["length"] = {
        "unit": "characters" if modality == "text" else "residues_or_bases",
        "summary": _length_summary(lengths),
        "total_valid_characters_or_bases": sum(lengths),
    }
    result["issues"] = invalid_examples
    return result


def build_report(record_paths: dict[str, Path]) -> dict[str, Any]:
    modalities = {
        modality: audit_modality(record_paths[modality], modality)
        for modality in MODALITIES
    }
    blockers: list[str] = []
    warnings: list[str] = []

    for modality, item in modalities.items():
        if not item["available"]:
            blockers.append(f"{modality}_file_missing")
            continue
        if item["rows"] == 0:
            blockers.append(f"{modality}_file_empty")
        if item["invalid_rows"]:
            blockers.append(f"{modality}_invalid_rows")
        if item["duplicate_record_id_count"]:
            blockers.append(f"{modality}_duplicate_record_ids")
        if item["cross_split_content_duplicate_count"]:
            blockers.append(f"{modality}_cross_split_content_duplicates")
        if item["split_counts"]["train"] == 0:
            blockers.append(f"{modality}_train_split_empty")
        if item["split_counts"]["validation"] == 0:
            blockers.append(f"{modality}_validation_split_empty")
        if item["lowercase_sequence_rows"]:
            warnings.append(f"{modality}_contains_lowercase_sequences")

    total_rows = sum(item["rows"] for item in modalities.values())
    total_valid = sum(item["valid_rows"] for item in modalities.values())
    return {
        "report_version": 1,
        "audit_type": "independent_multimodal_training_data",
        "status": "blocked" if blockers else "data_contract_passed_tokenizer_and_model_checks_pending",
        "summary": {
            "modalities": len(MODALITIES),
            "total_rows": total_rows,
            "total_valid_rows": total_valid,
            "total_invalid_rows": total_rows - total_valid,
            "by_modality": {
                modality: {
                    "rows": item["rows"],
                    "valid_rows": item["valid_rows"],
                    "invalid_rows": item["invalid_rows"],
                    "split_counts": item["split_counts"],
                }
                for modality, item in modalities.items()
            },
        },
        "modalities": modalities,
        "blockers": sorted(set(blockers)),
        "warnings": sorted(set(warnings)),
        "scope": {
            "read_only": True,
            "cross_modal_alignment_required": False,
            "biological_identity_inference": False,
            "gpu_or_model_loaded": False,
            "note": (
                "This audit validates independent modality records only. "
                "Tokenizer compatibility, model forward/backward, and GPU memory "
                "must be tested in later stages."
            ),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only quality and split audit for independent V3 modality training data."
    )
    parser.add_argument(
        "--input-dir", type=Path, default=Path("data/processed/unified_filtered_v3"),
        help="Directory containing dna.jsonl, rna.jsonl, protein.jsonl, and text.jsonl.",
    )
    for modality in MODALITIES:
        parser.add_argument(f"--{modality}-records", type=Path, default=None)
    parser.add_argument(
        "--report", type=Path,
        default=Path("reports/multimodal_training_data_audit_v3.json"),
    )
    parser.add_argument(
        "--strict", action="store_true",
        help="Exit with status 2 if any data-contract blocker is found.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    record_paths = {
        modality: getattr(args, f"{modality}_records")
        or args.input_dir / f"{modality}.jsonl"
        for modality in MODALITIES
    }
    report = build_report(record_paths)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"Readiness status: {report['status']}")
    print(
        "Rows: "
        f"{report['summary']['total_valid_rows']}/"
        f"{report['summary']['total_rows']} valid"
    )
    for modality in MODALITIES:
        item = report["modalities"][modality]
        splits = item["split_counts"]
        length = item["length"].get("summary", {})
        print(
            f"{modality}: rows={item['rows']} valid={item['valid_rows']} "
            f"invalid={item['invalid_rows']} "
            f"train={splits['train']} validation={splits['validation']} "
            f"test={splits['test']} length_p50={length.get('p50')} "
            f"length_p99={length.get('p99')}"
        )
    print(f"Blockers: {len(report['blockers'])}")
    for blocker in report["blockers"]:
        print(f"  BLOCKER: {blocker}")
    for warning in report["warnings"]:
        print(f"  WARNING: {warning}")
    print(f"Report: {args.report}")
    return 2 if args.strict and report["blockers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
