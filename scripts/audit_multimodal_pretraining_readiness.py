from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


MODALITIES = ("dna", "rna", "protein", "text")
SEQUENCE_ALPHABETS = {
    "dna": set("ACGTN"),
    "rna": set("ACGUN"),
    "protein": set("ACDEFGHIKLMNPQRSTVWYBZJXUO"),
}
EXPECTED_VOCAB_SIZES = {"dna": 4101, "rna": 4101, "protein": 31}


def _load_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: each JSONL row must be an object")
            yield line_number, value


def _sequence_record_status(record: dict[str, Any], modality: str) -> tuple[bool, str]:
    required = {"record_id", "modality", "entity", "sequence", "sequence_metadata"}
    missing = sorted(required - record.keys())
    if missing:
        return False, f"legacy_or_incomplete_schema_missing:{','.join(missing)}"
    if record.get("modality") != modality:
        return False, f"modality_mismatch:{record.get('modality')!r}"
    if not isinstance(record.get("record_id"), str) or not record["record_id"].strip():
        return False, "invalid_record_id"
    if not isinstance(record.get("entity"), dict) or not record["entity"].get("entity_id"):
        return False, "missing_entity_reference"
    sequence = record.get("sequence")
    if not isinstance(sequence, str) or not sequence:
        return False, "empty_sequence"
    metadata = record.get("sequence_metadata")
    if not isinstance(metadata, dict):
        return False, "missing_sequence_metadata"
    if metadata.get("length") != len(sequence):
        return False, "sequence_length_mismatch"
    invalid = set(sequence.upper()) - SEQUENCE_ALPHABETS[modality]
    if invalid:
        return False, f"invalid_symbols:{''.join(sorted(invalid))[:20]}"
    split = record.get("split")
    if split is not None and split not in {"train", "validation", "test"}:
        return False, "invalid_record_split"
    return True, "ok"


def _text_record_status(record: dict[str, Any]) -> tuple[bool, str]:
    if not {"record_id", "text"}.issubset(record):
        return False, "text_record_requires_record_id_and_text"
    if not isinstance(record.get("record_id"), str) or not record["record_id"].strip():
        return False, "invalid_record_id"
    if not isinstance(record.get("text"), str) or not record["text"].strip():
        return False, "empty_text"
    split = record.get("split")
    if split is not None and split not in {"train", "validation", "test"}:
        return False, "invalid_record_split"
    return True, "ok"


def audit_alignment(path: Path) -> tuple[dict[str, Any], dict[str, set[str]], list[str]]:
    counts = Counter()
    required_ids = {modality: set() for modality in MODALITIES}
    issues: list[str] = []
    seen_examples: set[str] = set()
    record_splits: dict[tuple[str, str], str] = {}
    pair_counts = Counter()

    for line_number, row in _load_jsonl(path):
        counts["total"] += 1
        example_id = row.get("example_id")
        split = row.get("split")
        pair = row.get("pair")
        if not isinstance(example_id, str) or not example_id:
            issues.append(f"alignment:{line_number}:missing_example_id")
            continue
        if example_id in seen_examples:
            issues.append(f"alignment:{line_number}:duplicate_example_id:{example_id}")
        seen_examples.add(example_id)
        if split not in {"train", "validation", "test"}:
            issues.append(f"alignment:{line_number}:invalid_split:{split!r}")
            continue
        counts[f"split:{split}"] += 1
        if not isinstance(pair, dict):
            issues.append(f"alignment:{line_number}:missing_pair_object")
            continue
        source_modality = pair.get("source_modality")
        target_modality = pair.get("target_modality")
        source_id = pair.get("source_record_id")
        target_id = pair.get("target_record_id")
        if source_modality not in MODALITIES or target_modality not in MODALITIES:
            issues.append(f"alignment:{line_number}:unknown_modality")
            continue
        if source_modality == target_modality:
            issues.append(f"alignment:{line_number}:same_modality_pair")
        if not isinstance(source_id, str) or not source_id:
            issues.append(f"alignment:{line_number}:invalid_source_record_id")
            continue
        if not isinstance(target_id, str) or not target_id:
            issues.append(f"alignment:{line_number}:invalid_target_record_id")
            continue
        if not pair.get("relation_id") or not pair.get("relation_type"):
            issues.append(f"alignment:{line_number}:missing_relation_metadata")
        evidence = pair.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            issues.append(f"alignment:{line_number}:missing_evidence")
        required_ids[source_modality].add(source_id)
        required_ids[target_modality].add(target_id)
        pair_counts[f"{source_modality}->{target_modality}"] += 1
        for modality, record_id in ((source_modality, source_id), (target_modality, target_id)):
            key = (modality, record_id)
            previous = record_splits.setdefault(key, split)
            if previous != split:
                issues.append(
                    f"alignment:{line_number}:cross_split_record:{modality}:{record_id}:{previous}/{split}"
                )

    return (
        {
            "path": str(path),
            "examples": counts["total"],
            "splits": {
                split: counts[f"split:{split}"]
                for split in ("train", "validation", "test")
            },
            "pair_types": dict(sorted(pair_counts.items())),
            "referenced_records": {
                modality: len(ids) for modality, ids in required_ids.items()
            },
        },
        required_ids,
        issues,
    )


def audit_record_file(path: Path, modality: str, required_ids: set[str]) -> dict[str, Any]:
    counts = Counter()
    found: set[str] = set()
    duplicate_required: set[str] = set()
    invalid_required: list[str] = []
    schema_examples: list[str] = []
    split_by_id: dict[str, str] = {}

    for line_number, row in _load_jsonl(path):
        counts["rows"] += 1
        record_id = row.get("record_id")
        # Legacy preparer outputs do not yet have the unified record_id/schema.
        if not isinstance(record_id, str) or not record_id:
            counts["legacy_rows"] += 1
            continue
        if record_id not in required_ids:
            continue
        if record_id in found:
            duplicate_required.add(record_id)
            continue
        found.add(record_id)
        if modality == "text":
            valid, reason = _text_record_status(row)
        else:
            valid, reason = _sequence_record_status(row, modality)
        if not valid:
            invalid_required.append(f"{record_id}:{reason}")
            continue
        counts["valid_referenced"] += 1
        if row.get("split") is not None:
            split_by_id[record_id] = row["split"]
        if len(schema_examples) < 3:
            schema_examples.append(record_id)

    missing = sorted(required_ids - found)
    return {
        "path": str(path),
        "rows": counts["rows"],
        "legacy_rows_without_record_id": counts["legacy_rows"],
        "referenced_records_found": len(found),
        "referenced_records_valid": counts["valid_referenced"],
        "missing_referenced_records": missing[:20],
        "missing_count": len(missing),
        "duplicate_referenced_record_ids": sorted(duplicate_required),
        "invalid_referenced_records": invalid_required[:20],
        "valid_examples": schema_examples,
        "split_by_record_id": split_by_id,
    }


def audit_readiness(
    alignment_path: Path,
    record_paths: dict[str, Path],
) -> dict[str, Any]:
    alignment, required_ids, alignment_issues = audit_alignment(alignment_path)
    modality_coverage = {
        modality: {
            "referenced_records": len(required_ids[modality]),
            "covered": bool(required_ids[modality]),
        }
        for modality in MODALITIES
    }
    missing_modalities = [
        modality for modality in MODALITIES
        if not modality_coverage[modality]["covered"]
    ]
    alignment["modality_coverage"] = modality_coverage
    alignment["missing_modalities"] = missing_modalities

    records: dict[str, Any] = {}
    issues = list(alignment_issues)
    blockers: list[str] = []
    if missing_modalities:
        blockers.append("missing_modality_coverage")

    for modality in MODALITIES:
        path = record_paths[modality]
        if not path.is_file():
            records[modality] = {"path": str(path), "available": False}
            if required_ids[modality]:
                blockers.append(f"{modality}_record_file_missing")
            continue
        result = audit_record_file(path, modality, required_ids[modality])
        result["available"] = True
        records[modality] = result
        if result["missing_count"]:
            blockers.append(f"{modality}_referenced_records_missing")
        if result["duplicate_referenced_record_ids"]:
            blockers.append(f"{modality}_duplicate_record_ids")
        if result["invalid_referenced_records"]:
            blockers.append(f"{modality}_invalid_records")
        if result["legacy_rows_without_record_id"] and required_ids[modality]:
            issues.append(
                f"{modality}:file_contains_legacy_rows_without_unified_record_id"
            )

    # Record-level split labels, when present, must agree with alignment labels.
    for modality, result in records.items():
        if not result.get("available"):
            continue
        expected: dict[str, str] = {}
        for line_number, row in _load_jsonl(alignment_path):
            pair = row.get("pair", {})
            if not isinstance(pair, dict):
                continue
            for side in ("source", "target"):
                if pair.get(f"{side}_modality") == modality:
                    record_id = pair.get(f"{side}_record_id")
                    if isinstance(record_id, str) and row.get("split") in {
                        "train", "validation", "test"
                    }:
                        expected[record_id] = row["split"]
        for record_id, actual_split in result.get("split_by_record_id", {}).items():
            if record_id in expected and actual_split != expected[record_id]:
                blockers.append(f"{modality}_record_split_mismatch")
                issues.append(
                    f"{modality}:{record_id}:record_split={actual_split},alignment_split={expected[record_id]}"
                )

    if alignment["examples"] == 0:
        blockers.append("alignment_dataset_empty")
    if alignment["splits"]["train"] == 0:
        blockers.append("train_split_empty")
    if alignment["splits"]["validation"] == 0:
        blockers.append("validation_split_empty")
    if alignment_issues:
        blockers.append("alignment_metadata_invalid")

    # Text encoder/tokenizer assets are not guessed by this data-only audit.
    report = {
        "report_version": 1,
        "status": "blocked" if blockers else "data_contract_passed_model_checks_pending",
        "alignment": alignment,
        "records": records,
        "tokenizer_contract": {
            "expected_vocab_sizes": EXPECTED_VOCAB_SIZES,
            "text": "project-specific tokenizer/checkpoint must be supplied and validated separately",
        },
        "model_checks": {
            "encoder_checkpoints_loaded": False,
            "pooled_hidden_dimensions_verified": False,
            "tokenizer_checkpoint_compatibility_verified": False,
            "note": "This audit is data-only; it does not load model checkpoints or allocate GPU memory.",
        },
        "blockers": sorted(set(blockers)),
        "issues": issues[:200],
        "notes": [
            "Alignment examples must be evidence-backed and split-safe.",
            "Every referenced record must use the unified SequenceRecord or BioTextRecord JSONL contract.",
            "Legacy prepare_dna/prepare_rna/prepare_protein outputs require an explicit, audited conversion before AlignmentPairDataset can consume them.",
            "Text corpus .txt files are not BioTextRecord JSONL and cannot be used as alignment record files.",
            "Run a small real-data CPU batch before attempting CUDA training.",
        ],
    }
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Read-only preflight audit for V3 four-modality real-data pretraining."
    )
    parser.add_argument("--alignment-jsonl", required=True)
    for modality in MODALITIES:
        parser.add_argument(f"--{modality}-records", required=True)
    parser.add_argument("--report", default="data/reports/multimodal_pretraining_readiness.json")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 2 unless all data-contract checks pass.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    alignment_path = Path(args.alignment_jsonl)
    if not alignment_path.is_file():
        raise FileNotFoundError(alignment_path)
    record_paths = {
        modality: Path(getattr(args, f"{modality}_records"))
        for modality in MODALITIES
    }
    report = audit_readiness(alignment_path, record_paths)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Readiness status: {report['status']}")
    print(f"Alignment examples: {report['alignment']['examples']}")
    print(f"Missing modality coverage: {', '.join(report['alignment']['missing_modalities']) or 'none'}")
    for modality in MODALITIES:
        item = report["records"][modality]
        print(
            f"{modality}: available={item.get('available', False)} "
            f"rows={item.get('rows', 0)} "
            f"referenced_valid={item.get('referenced_records_valid', 0)} "
            f"missing={item.get('missing_count', 0)}"
        )
    print(f"Blockers: {len(report['blockers'])}")
    print(f"Report: {report_path}")
    return 2 if args.strict and report["blockers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
