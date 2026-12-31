from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Iterator, TextIO


def open_text(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="ascii", errors="replace")
    return path.open("r", encoding="ascii", errors="replace")


def parse_fasta(path: Path) -> Iterator[tuple[str, str]]:
    header: str | None = None
    parts: list[str] = []
    with open_text(path) as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(parts)
                header = line[1:].strip()
                parts = []
            else:
                if header is None:
                    raise ValueError("FASTA sequence encountered before header")
                parts.append(line)
    if header is not None:
        yield header, "".join(parts)


def parse_header(header: str) -> dict[str, str]:
    first = header.split()[0]
    fields: dict[str, str] = {}
    fields["transcript_id"] = first
    for item in header.split()[1:]:
        if "=" in item:
            key, value = item.split("=", 1)
            fields[key] = value
    fields.setdefault("gene_id", "")
    fields.setdefault("gene_name", "")
    return fields


def normalize_rna_sequence(sequence: str) -> tuple[str, dict[str, int | float]]:
    sequence = sequence.upper().replace("T", "U")
    counts = Counter(sequence)
    allowed = set("ACGU")
    invalid_count = sum(count for base, count in counts.items() if base not in allowed)
    normalized = "".join(base if base in allowed else "N" for base in sequence)
    final_counts = Counter(normalized)
    length = len(normalized)
    valid_count = sum(final_counts[base] for base in "ACGU")
    stats: dict[str, int | float] = {
        "length": length,
        "A": final_counts["A"],
        "C": final_counts["C"],
        "G": final_counts["G"],
        "U": final_counts["U"],
        "N": final_counts["N"],
        "invalid_symbols_mapped_to_N": invalid_count,
        "valid_fraction": valid_count / max(1, length),
        "n_fraction": final_counts["N"] / max(1, length),
        "gc_fraction": (final_counts["G"] + final_counts["C"]) / max(1, length),
    }
    return normalized, stats


def stable_split(identifier: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{identifier}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / (1 << 64)
    if value < 0.80:
        return "train"
    if value < 0.90:
        return "validation"
    return "test"


def write_record(
    output: TextIO,
    header: str,
    sequence: str,
    metadata: dict[str, str],
    start: int,
    end: int,
    split: str,
    stats: dict[str, int | float],
) -> None:
    chunk = sequence[start:end]
    if not chunk:
        return
    record = {
        "transcript_id": metadata["transcript_id"],
        "gene_id": metadata["gene_id"],
        "gene_name": metadata["gene_name"],
        "header": header,
        "start": start,
        "end": end,
        "length": len(chunk),
        "split": split,
        "sequence": chunk,
        "valid_fraction": stats["valid_fraction"],
        "gc_fraction": stats["gc_fraction"],
        "n_fraction": stats["n_fraction"],
        "sha256": hashlib.sha256(chunk.encode("ascii")).hexdigest(),
    }
    output.write(json.dumps(record, ensure_ascii=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare RNA transcript FASTA sequences for V2 RNA MLM training."
    )
    parser.add_argument(
        "--input",
        "--fasta",
        dest="input",
        required=True,
        help="Transcript FASTA (.fa/.fasta/.fa.gz/.fasta.gz).",
    )
    parser.add_argument("--output-dir", default="data/processed/rna")
    parser.add_argument("--train-output")
    parser.add_argument("--validation-output")
    parser.add_argument("--test-output")
    parser.add_argument("--chunk-size", type=int, default=4096)
    parser.add_argument("--stride", type=int, default=2048)
    parser.add_argument("--min-valid-fraction", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    if args.chunk_size <= 0 or args.stride <= 0:
        raise ValueError("chunk-size and stride must be positive")
    if not 0.0 <= args.min_valid_fraction <= 1.0:
        raise ValueError("min-valid-fraction must be in [0, 1]")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_path = Path(args.train_output or output_dir / "train.jsonl")
    validation_path = Path(args.validation_output or output_dir / "validation.jsonl")
    test_path = Path(args.test_output or output_dir / "test.jsonl")
    train_path.parent.mkdir(parents=True, exist_ok=True)
    validation_path.parent.mkdir(parents=True, exist_ok=True)
    test_path.parent.mkdir(parents=True, exist_ok=True)

    counts = {"train": 0, "validation": 0, "test": 0}
    excluded = {"low_quality": 0}

    handles: dict[str, TextIO] = {}
    try:
        handles["train"] = train_path.open("w", encoding="utf-8")
        handles["validation"] = validation_path.open("w", encoding="utf-8")
        handles["test"] = test_path.open("w", encoding="utf-8")

        for header, raw_sequence in parse_fasta(input_path):
            metadata = parse_header(header)
            sequence, stats = normalize_rna_sequence(raw_sequence)
            if stats["valid_fraction"] < args.min_valid_fraction:
                excluded["low_quality"] += 1
                continue
            split = stable_split(metadata["transcript_id"], args.seed)

            for start in range(0, len(sequence), args.stride):
                end = min(start + args.chunk_size, len(sequence))
                write_record(
                    handles[split],
                    header,
                    sequence,
                    metadata,
                    start,
                    end,
                    split,
                    stats,
                )
                counts[split] += 1
    finally:
        for handle in handles.values():
            handle.close()

    print(
        f"[RNA Preparation] train={counts['train']} "
        f"validation={counts['validation']} test={counts['test']} "
        f"excluded={excluded}"
    )


if __name__ == "__main__":
    main()
