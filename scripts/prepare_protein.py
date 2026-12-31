from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterator, TextIO


AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWYBZJXUO")
HEADER_FIELD = re.compile(r"\[([^=\]]+)=([^\]]*)\]")


def open_text(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="ascii", errors="replace")
    return path.open("r", encoding="ascii", errors="replace")


def parse_fasta(path: Path) -> Iterator[tuple[str, str]]:
    header: str | None = None
    sequence_parts: list[str] = []
    with open_text(path) as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(sequence_parts)
                header = line[1:].strip()
                sequence_parts = []
            else:
                if header is None:
                    raise ValueError("FASTA sequence encountered before header.")
                sequence_parts.append(line)
    if header is not None:
        yield header, "".join(sequence_parts)


def parse_header(header: str) -> dict[str, str]:
    fields = {
        key.strip().lower(): value.strip()
        for key, value in HEADER_FIELD.findall(header)
    }
    accession = header.split()[0]
    return {
        "protein_id": accession,
        "gene_id": fields.get("gene_id", ""),
        "gene_name": fields.get("gene", fields.get("gene_name", "")),
        "protein_name": fields.get("protein", ""),
    }


def normalize_protein_sequence(sequence: str) -> tuple[str, int]:
    sequence = sequence.upper()
    invalid_count = sum(1 for residue in sequence if residue not in AMINO_ACIDS)
    normalized = "".join(
        residue if residue in AMINO_ACIDS else "X"
        for residue in sequence
    )
    return normalized, invalid_count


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
    invalid_symbols: int,
) -> None:
    chunk = sequence[start:end]
    if not chunk:
        return
    output.write(
        json.dumps(
            {
                **metadata,
                "header": header,
                "start": start,
                "end": end,
                "length": len(chunk),
                "split": split,
                "sequence": chunk,
                "invalid_symbols_mapped_to_X": invalid_symbols,
                "sha256": hashlib.sha256(chunk.encode("ascii")).hexdigest(),
            },
            ensure_ascii=True,
        )
        + "\n"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare protein FASTA into split JSONL MLM datasets."
    )
    parser.add_argument(
        "--input",
        "--fasta",
        dest="input",
        required=True,
        help="Protein FASTA (.fa/.fasta/.faa/.fna, optionally .gz).",
    )
    parser.add_argument("--output-dir", default="data/processed/protein")
    parser.add_argument("--train-output")
    parser.add_argument("--validation-output")
    parser.add_argument("--test-output")
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Chunk stride; defaults to chunk-size for non-overlapping chunks.",
    )
    parser.add_argument("--min-length", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(input_path)
    stride = args.chunk_size if args.stride is None else args.stride
    if args.chunk_size <= 0 or stride <= 0:
        raise ValueError("chunk-size and stride must be positive.")
    if args.min_length <= 0:
        raise ValueError("min-length must be positive.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_paths = {
        "train": Path(args.train_output or output_dir / "train.jsonl"),
        "validation": Path(
            args.validation_output or output_dir / "validation.jsonl"
        ),
        "test": Path(args.test_output or output_dir / "test.jsonl"),
    }
    resolved_outputs = [path.resolve() for path in output_paths.values()]
    if len(set(resolved_outputs)) != len(resolved_outputs):
        raise ValueError("Train, validation and test output paths must be distinct.")
    if input_path.resolve() in resolved_outputs:
        raise ValueError("FASTA input must not overwrite a JSONL output.")
    for path in output_paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    counts = Counter()
    excluded_short = 0
    handles: dict[str, TextIO] = {}
    try:
        for split, path in output_paths.items():
            handles[split] = path.open("w", encoding="utf-8")
        for header, raw_sequence in parse_fasta(input_path):
            metadata = parse_header(header)
            sequence, invalid_symbols = normalize_protein_sequence(raw_sequence)
            if len(sequence) < args.min_length:
                excluded_short += 1
                continue
            split = stable_split(metadata["protein_id"], args.seed)
            for start in range(0, len(sequence), stride):
                end = min(start + args.chunk_size, len(sequence))
                write_record(
                    handles[split],
                    header,
                    sequence,
                    metadata,
                    start,
                    end,
                    split,
                    invalid_symbols,
                )
                counts[split] += 1
    finally:
        for handle in handles.values():
            handle.close()

    print(
        f"[Protein Preparation] train={counts['train']} "
        f"validation={counts['validation']} test={counts['test']} "
        f"excluded_short={excluded_short}"
    )


if __name__ == "__main__":
    main()
