from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# ------------------------------------------------------------
# Project configuration
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from genome_models.dna.dataset import (
    DNAKmerTokenizer,
    DNAMaskedDataset,
)

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "dna"

DEFAULT_REPORT = (
    PROJECT_ROOT
    / "data"
    / "reports"
    / "dna_dataset_audit.json"
)

SPLITS = ("train", "validation", "test")

VALID_BASES = frozenset("ACGTU")

# Special token IDs defined by the current project tokenizer.
MASK_TOKEN_ID = 2


# ------------------------------------------------------------
# Arguments
# ------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit GenomeGPT DNA datasets."
    )

    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT,
    )

    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--stride", type=int, default=1)

    parser.add_argument("--max-length", type=int, default=1024)

    parser.add_argument(
        "--mask-probability",
        type=float,
        default=0.15,
    )

    parser.add_argument(
        "--mean-span-length",
        type=float,
        default=3.0,
    )

    parser.add_argument(
        "--min-window-tokens",
        type=int,
        default=32,
    )

    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--max-windows",
        type=int,
        default=0,
        help="0 means audit all windows.",
    )

    return parser.parse_args()


# ------------------------------------------------------------
# JSONL loading
# ------------------------------------------------------------

def load_jsonl(
    path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:

    records = []
    errors = []

    with path.open("r", encoding="utf-8") as f:

        for line_number, line in enumerate(f, start=1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as exc:
                errors.append({
                    "line": line_number,
                    "error": str(exc),
                })
                continue

            if not isinstance(record, dict):
                errors.append({
                    "line": line_number,
                    "error": "JSON record must be an object.",
                })
                continue

            records.append(record)

    return records, {
        "parse_error_count": len(errors),
        "parse_errors": errors[:20],
    }


# ------------------------------------------------------------
# K-mer statistics
# ------------------------------------------------------------

def count_valid_kmers(
    sequence: str,
    k: int,
    stride: int,
) -> dict[str, int]:

    sequence = sequence.upper()

    total = max(
        0,
        (len(sequence) - k) // stride + 1,
    )

    if total == 0:
        return {
            "total_kmers": 0,
            "valid_kmers": 0,
            "invalid_kmers": 0,
        }

    # Prefix sum:
    # prefix[i] = number of invalid bases in sequence[:i]
    prefix = [0]

    for base in sequence:
        prefix.append(
            prefix[-1] + (base not in VALID_BASES)
        )

    valid = 0

    for token_index in range(total):

        start = token_index * stride
        end = start + k

        invalid_count = prefix[end] - prefix[start]

        if invalid_count == 0:
            valid += 1

    return {
        "total_kmers": total,
        "valid_kmers": valid,
        "invalid_kmers": total - valid,
    }


# ------------------------------------------------------------
# Sequence and record quality
# ------------------------------------------------------------

def audit_records(
    records: list[dict[str, Any]],
    k: int,
    stride: int,
    expected_split: str,
) -> dict[str, Any]:

    chromosome_counts = Counter()
    split_counts = Counter()
    base_counts = Counter()

    total_bases = 0

    total_kmers = 0
    valid_kmers = 0
    invalid_kmers = 0

    invalid_symbols = 0

    missing_fields = 0
    invalid_intervals = 0
    length_mismatches = 0

    intervals = []
    record_errors = []

    required_fields = (
        "chromosome",
        "start",
        "end",
        "sequence",
    )

    for index, record in enumerate(records):

        chromosome = str(
            record.get("chromosome", "UNKNOWN")
        )

        sequence = str(
            record.get("sequence", "")
        ).upper()

        split = str(
            record.get("split", "UNKNOWN")
        )

        chromosome_counts[chromosome] += 1
        split_counts[split] += 1

        missing = [
            field
            for field in required_fields
            if field not in record
        ]

        if missing:
            missing_fields += 1

            if len(record_errors) < 100:
                record_errors.append({
                    "record_index": index,
                    "error": f"Missing fields: {missing}",
                })

        for base in sequence:
            base_counts[base] += 1

        total_bases += len(sequence)

        invalid_symbols += sum(
            base not in VALID_BASES and base != "N"
            for base in sequence
        )

        kmer_stats = count_valid_kmers(
            sequence,
            k,
            stride,
        )

        total_kmers += kmer_stats["total_kmers"]
        valid_kmers += kmer_stats["valid_kmers"]
        invalid_kmers += kmer_stats["invalid_kmers"]

        try:
            start = int(record["start"])
            end = int(record["end"])

        except (KeyError, TypeError, ValueError):

            invalid_intervals += 1
            continue

        if start < 0 or end <= start:

            invalid_intervals += 1
            continue

        if end - start != len(sequence):

            length_mismatches += 1

            if len(record_errors) < 100:
                record_errors.append({
                    "record_index": index,
                    "error": (
                        f"Coordinate length {end - start} "
                        f"does not match sequence length "
                        f"{len(sequence)}."
                    ),
                })

        intervals.append({
            "chromosome": chromosome,
            "start": start,
            "end": end,
            "record_index": index,
        })

    return {
        "record_count": len(records),

        "expected_split": expected_split,

        "observed_split_counts": dict(split_counts),

        "chromosome_counts": dict(chromosome_counts),

        "base_counts": dict(base_counts),

        "sequence": {
            "total_bases": total_bases,

            "invalid_symbols_excluding_N": invalid_symbols,

            "base_fractions": {
                base: (
                    base_counts[base] / total_bases
                    if total_bases
                    else 0.0
                )
                for base in ("A", "C", "G", "T", "N")
            },
        },

        "kmer": {
            "k": k,
            "stride": stride,

            "total_kmers": total_kmers,
            "valid_kmers": valid_kmers,
            "invalid_kmers": invalid_kmers,

            "valid_kmer_ratio": (
                valid_kmers / total_kmers
                if total_kmers
                else 0.0
            ),

            "invalid_kmer_ratio": (
                invalid_kmers / total_kmers
                if total_kmers
                else 0.0
            ),
        },

        "integrity": {
            "records_with_missing_fields": missing_fields,
            "invalid_intervals": invalid_intervals,

            "coordinate_sequence_length_mismatches": (
                length_mismatches
            ),

            "record_error_count": len(record_errors),
            "record_errors": record_errors,
        },

        "_intervals": intervals,
    }


# ------------------------------------------------------------
# Genomic interval overlap detection
# ------------------------------------------------------------

def count_interval_overlaps(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    same_collection: bool = False,
) -> dict[str, Any]:

    """
    Detect overlapping genomic intervals.

    Coordinates use half-open intervals:

        [start, end)

    For example:

        [100, 200)
        [200, 300)

    These two intervals do NOT overlap.

    When same_collection=True, a record is never compared
    against itself, and each pair is counted only once.
    """

    events = []

    for item in left:
        events.append({
            **item,
            "_side": 0,
        })

    for item in right:
        events.append({
            **item,
            "_side": 1,
        })

    events.sort(
        key=lambda x: (
            x["chromosome"],
            x["start"],
            x["end"],
        )
    )

    active = {}
    count = 0
    examples = []

    current_chromosome = None

    for item in events:

        chromosome = item["chromosome"]

        if chromosome != current_chromosome:

            active = {
                0: [],
                1: [],
            }

            current_chromosome = chromosome

        start = item["start"]
        end = item["end"]
        side = item["_side"]

        # Remove intervals that have already ended.
        for active_side in (0, 1):

            active[active_side] = [
                previous
                for previous in active[active_side]
                if previous["end"] > start
            ]

        if same_collection:

            candidates = (
                active[0] + active[1]
            )

        else:

            candidates = active[1 - side]

        for previous in candidates:

            # Ignore self-comparison.
            if (
                previous["record_index"]
                == item["record_index"]
                and same_collection
            ):
                continue

            overlap_start = max(
                start,
                previous["start"],
            )

            overlap_end = min(
                end,
                previous["end"],
            )

            if overlap_start >= overlap_end:
                continue

            count += 1

            if len(examples) < 20:

                examples.append({
                    "chromosome": chromosome,

                    "left_record_index": (
                        previous["record_index"]
                    ),

                    "right_record_index": (
                        item["record_index"]
                    ),

                    "overlap_start": overlap_start,
                    "overlap_end": overlap_end,

                    "overlap_bp": (
                        overlap_end - overlap_start
                    ),
                })

        active[side].append(item)

    return {
        "overlap_pair_count": count,
        "examples": examples,
    }


# ------------------------------------------------------------
# Actual MLM dataset audit
# ------------------------------------------------------------

def audit_mlm(
    jsonl_path: Path,
    tokenizer: DNAKmerTokenizer,
    args: argparse.Namespace,
) -> dict[str, Any]:

    """
    Audit actual DNAMaskedDataset output.

    labels != -100:
        Tokens contributing to MLM loss.

    input_ids == MASK_TOKEN_ID and labels == -100:
        Additional overlap guard masks.
    """

    dataset = DNAMaskedDataset(
        jsonl_path=jsonl_path,

        tokenizer=tokenizer,

        max_length=args.max_length,

        mask_probability=args.mask_probability,

        mean_span_length=args.mean_span_length,

        overlap_guard=True,

        min_window_tokens=args.min_window_tokens,

        seed=args.seed,
    )

    total_windows = len(dataset)

    windows_to_audit = total_windows

    if args.max_windows > 0:
        windows_to_audit = min(
            total_windows,
            args.max_windows,
        )

    total_positions = 0

    target_tokens = 0
    guard_tokens = 0

    no_target_windows = 0
    failed_windows = 0

    errors = []

    try:

        for index in range(windows_to_audit):

            try:

                sample = dataset[index]

                input_ids = sample["input_ids"]

                labels = sample["labels"]

                attention_mask = (
                    sample["attention_mask"].bool()
                )

                active_input_ids = input_ids[
                    attention_mask
                ]

                active_labels = labels[
                    attention_mask
                ]

                active_count = int(
                    attention_mask.sum().item()
                )

                total_positions += active_count

                # Actual MLM targets.
                target_mask = active_labels.ne(-100)

                target_count = int(
                    target_mask.sum().item()
                )

                target_tokens += target_count

                # Additional overlap guard positions.
                #
                # MLM target positions are excluded because
                # their labels are not -100.
                guard_mask = (
                    active_input_ids.eq(MASK_TOKEN_ID)
                    &
                    active_labels.eq(-100)
                )

                guard_count = int(
                    guard_mask.sum().item()
                )

                guard_tokens += guard_count

                if target_count == 0:
                    no_target_windows += 1

            except Exception as exc:

                failed_windows += 1

                if len(errors) < 20:

                    errors.append({
                        "window_index": index,
                        "error": repr(exc),
                    })

    finally:

        dataset.close()

    return {
        "total_dataset_windows": total_windows,

        "windows_audited": windows_to_audit,

        "windows_not_audited": (
            total_windows - windows_to_audit
        ),

        "max_length": args.max_length,

        "mask_probability": args.mask_probability,

        "mean_span_length": args.mean_span_length,

        "overlap_guard": True,

        "total_active_positions": total_positions,

        "mlm_target_tokens": target_tokens,

        "mlm_target_ratio": (
            target_tokens / total_positions
            if total_positions
            else 0.0
        ),

        "overlap_guard_tokens": guard_tokens,

        "overlap_guard_ratio": (
            guard_tokens / total_positions
            if total_positions
            else 0.0
        ),

        "effective_loss_tokens": target_tokens,

        "windows_without_targets": no_target_windows,

        "failed_windows": failed_windows,

        "errors": errors,
    }


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main() -> int:

    args = parse_args()

    if args.k <= 0:
        raise SystemExit("--k must be positive.")

    if args.stride <= 0:
        raise SystemExit("--stride must be positive.")

    if args.max_length <= 0:
        raise SystemExit("--max-length must be positive.")

    if not 0.0 < args.mask_probability < 1.0:
        raise SystemExit(
            "--mask-probability must be between 0 and 1."
        )

    if args.max_windows < 0:
        raise SystemExit("--max-windows cannot be negative.")

    tokenizer = DNAKmerTokenizer(
        k=args.k,
        stride=args.stride,
    )

    report = {

        "audit_timestamp_utc": (
            datetime.now(timezone.utc).isoformat()
        ),

        "project": "GenomeGPT",

        "dataset": {
            "data_dir": str(args.data_dir.resolve()),

            "k": args.k,

            "stride": args.stride,

            "vocab_size": tokenizer.vocab_size,

            "tokenizer": "DNAKmerTokenizer",

            "dataset_class": "DNAMaskedDataset",
        },

        "splits": {},

        "interval_overlap_checks": {},
    }

    interval_data = {}

    # --------------------------------------------------------
    # Audit each split
    # --------------------------------------------------------

    for split in SPLITS:

        path = args.data_dir / f"{split}.jsonl"

        print()
        print("=" * 60)
        print(f"AUDITING: {split.upper()}")
        print("=" * 60)

        if not path.is_file():

            print(f"[ERROR] File not found: {path}")

            report["splits"][split] = {
                "error": f"File not found: {path}"
            }

            interval_data[split] = []

            continue

        # Step 1: Load JSONL.
        print("[1/3] Loading JSONL...")

        records, parse_stats = load_jsonl(path)

        print(
            f"      Records: {len(records):,}"
        )

        # Step 2: Sequence and K-mer quality.
        print("[2/3] Auditing sequence and K-mer quality...")

        record_stats = audit_records(
            records,
            args.k,
            args.stride,
            split,
        )

        interval_data[split] = record_stats.pop(
            "_intervals"
        )

        # Step 3: Actual MLM Dataset.
        print("[3/3] Auditing actual MLM windows...")

        mlm_stats = audit_mlm(
            path,
            tokenizer,
            args,
        )

        report["splits"][split] = {

            "file": str(path.resolve()),

            "jsonl": parse_stats,

            "records": record_stats,

            "mlm": mlm_stats,
        }

        print(
            "      Valid K-mer ratio: "
            f"{record_stats['kmer']['valid_kmer_ratio']:.4%}"
        )

        print(
            "      Invalid K-mer ratio: "
            f"{record_stats['kmer']['invalid_kmer_ratio']:.4%}"
        )

        print(
            "      MLM target ratio: "
            f"{mlm_stats['mlm_target_ratio']:.4%}"
        )

        print(
            "      Overlap guard ratio: "
            f"{mlm_stats['overlap_guard_ratio']:.4%}"
        )

        print(
            "      Effective loss tokens: "
            f"{mlm_stats['effective_loss_tokens']:,}"
        )

        print(
            "      Failed windows: "
            f"{mlm_stats['failed_windows']}"
        )

    # --------------------------------------------------------
    # Coordinate overlap checks
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("GENOMIC INTERVAL OVERLAP CHECK")
    print("=" * 60)

    # Check overlaps inside each split.
    for split in SPLITS:

        key = f"{split}_within"

        report["interval_overlap_checks"][key] = (
            count_interval_overlaps(
                interval_data[split],
                interval_data[split],
                same_collection=True,
            )
        )

        count = report[
            "interval_overlap_checks"
        ][key]["overlap_pair_count"]

        print(
            f"{key}: {count}"
        )

    # Check overlaps between different splits.
    for i, left_split in enumerate(SPLITS):

        for right_split in SPLITS[i + 1:]:

            key = f"{left_split}_vs_{right_split}"

            report["interval_overlap_checks"][key] = (
                count_interval_overlaps(
                    interval_data[left_split],
                    interval_data[right_split],
                    same_collection=False,
                )
            )

            count = report[
                "interval_overlap_checks"
            ][key]["overlap_pair_count"]

            print(
                f"{key}: {count}"
            )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    cross_split_keys = (
        "train_vs_validation",
        "train_vs_test",
        "validation_vs_test",
    )

    cross_split_overlap_count = sum(
        report["interval_overlap_checks"]
        .get(key, {})
        .get("overlap_pair_count", 0)

        for key in cross_split_keys
    )

    files_found = all(
        "error" not in report["splits"].get(split, {})
        for split in SPLITS
    )

    zero_parse_errors = all(
        report["splits"]
        .get(split, {})
        .get("jsonl", {})
        .get("parse_error_count", 0) == 0

        for split in SPLITS
    )

    zero_mlm_failures = all(
        report["splits"]
        .get(split, {})
        .get("mlm", {})
        .get("failed_windows", 0) == 0

        for split in SPLITS
    )

    zero_internal_overlaps = all(
        report["interval_overlap_checks"]
        .get(f"{split}_within", {})
        .get("overlap_pair_count", 0) == 0

        for split in SPLITS
    )

    report["summary"] = {

        "all_split_files_found": files_found,

        "all_splits_have_zero_parse_errors": (
            zero_parse_errors
        ),

        "all_splits_have_zero_mlm_failures": (
            zero_mlm_failures
        ),

        "all_splits_have_zero_internal_overlaps": (
            zero_internal_overlaps
        ),

        "cross_split_overlap_pair_count": (
            cross_split_overlap_count
        ),

        "cross_split_leakage_detected": (
            cross_split_overlap_count > 0
        ),

        "audit_completed": (
            files_found
            and zero_parse_errors
            and zero_mlm_failures
        ),
    }

    # --------------------------------------------------------
    # Write JSON report
    # --------------------------------------------------------

    args.report.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.report.open(
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            ensure_ascii=False,
            indent=2,
        )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print()
    print("=" * 60)
    print("DNA DATASET AUDIT COMPLETE")
    print("=" * 60)

    print(
        f"Report: {args.report.resolve()}"
    )

    print(
        "All split files found: "
        f"{files_found}"
    )

    print(
        "JSON parse errors: "
        f"{not zero_parse_errors}"
    )

    print(
        "MLM failures: "
        f"{not zero_mlm_failures}"
    )

    print(
        "Internal interval overlaps: "
        f"{not zero_internal_overlaps}"
    )

    print(
        "Cross-split leakage detected: "
        f"{cross_split_overlap_count > 0}"
    )

    print(
        "Audit completed successfully: "
        f"{report['summary']['audit_completed']}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())