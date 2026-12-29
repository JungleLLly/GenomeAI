from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterator, TextIO


REFSEQ_TO_CHROMOSOME = {
    "NC_000001": "chr1",
    "NC_000002": "chr2",
    "NC_000003": "chr3",
    "NC_000004": "chr4",
    "NC_000005": "chr5",
    "NC_000006": "chr6",
    "NC_000007": "chr7",
    "NC_000008": "chr8",
    "NC_000009": "chr9",
    "NC_000010": "chr10",
    "NC_000011": "chr11",
    "NC_000012": "chr12",
    "NC_000013": "chr13",
    "NC_000014": "chr14",
    "NC_000015": "chr15",
    "NC_000016": "chr16",
    "NC_000017": "chr17",
    "NC_000018": "chr18",
    "NC_000019": "chr19",
    "NC_000020": "chr20",
    "NC_000021": "chr21",
    "NC_000022": "chr22",
    "NC_000023": "chrX",
    "NC_000024": "chrY",
    "NC_012920": "chrM",
}


def open_text(path: Path):
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="ascii", errors="replace")
    return path.open("r", encoding="ascii", errors="replace")


def parse_fasta(path: Path) -> Iterator[tuple[str, str]]:
    """Yield FASTA header and sequence."""

    header = None
    parts: list[str] = []

    with open_text(path) as file:
        for line in file:
            line = line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(parts)
                header = line[1:]
                parts = []
            else:
                if header is None:
                    raise ValueError("FASTA sequence encountered before header")
                parts.append(line)

    if header is not None:
        yield header, "".join(parts)



def identify_chromosome(header: str):
    """
    Identify primary chromosomes using RefSeq accession only.

    Example:
        NC_000022.11 -> chr22

    Do not identify unlocalized scaffolds, patches,
    or alternate loci by their header description.
    """
    token = header.strip().split()[0].lstrip(">")

    # Remove accession version:
    # NC_000022.11 -> NC_000022
    accession = token.split(".", 1)[0]

    return REFSEQ_TO_CHROMOSOME.get(accession)



def normalize_sequence(sequence: str) -> tuple[str, dict]:
    """
    Keep coordinates unchanged.
    A/C/G/T remain unchanged; U becomes T.
    All ambiguous IUPAC bases and invalid symbols become N.
    """

    sequence = sequence.upper().replace("U", "T")
    allowed = set("ACGTN")
    counts = Counter(sequence)

    invalid_count = sum(
        count for base, count in counts.items() if base not in allowed
    )

    normalized = "".join(
        base if base in allowed else "N"
        for base in sequence
    )

    final_counts = Counter(normalized)
    length = len(normalized)

    stats = {
        "length": length,
        "A": final_counts["A"],
        "C": final_counts["C"],
        "G": final_counts["G"],
        "T": final_counts["T"],
        "N": final_counts["N"],
        "invalid_symbols_mapped_to_N": invalid_count,
        "gc_fraction": (
            (final_counts["G"] + final_counts["C"]) / max(1, length)
        ),
        "n_fraction": final_counts["N"] / max(1, length),
        "valid_fraction": (
            sum(final_counts[b] for b in "ACGT") / max(1, length)
        ),
    }

    return normalized, stats


def sequence_sha256(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def write_chunk(
    output: TextIO,
    chromosome: str,
    header: str,
    sequence: str,
    start: int,
    end: int,
    split: str,
    stats: dict,
) -> None:
    record = {
        "chromosome": chromosome,
        "reference_header": header,
        "start": start,
        "end": end,
        "length": len(sequence),
        "split": split,
        "sequence": sequence,
        "valid_fraction": stats["valid_fraction"],
        "gc_fraction": stats["gc_fraction"],
        "n_fraction": stats["n_fraction"],
        "sha256": sequence_sha256(sequence),
    }

    output.write(json.dumps(record, ensure_ascii=True) + "\n")


def process_record(
    header: str,
    raw_sequence: str,
    handles: dict[str, TextIO],
    qc: dict,
    chunk_size: int,
    stride: int,
    gap_bp: int,
    min_valid_fraction: float,
) -> None:
    chromosome = identify_chromosome(header)

    if chromosome is None:
        qc["excluded_unrecognized_records"] += 1
        return

    sequence, stats = normalize_sequence(raw_sequence)
    length = len(sequence)

    item = qc["chromosomes"].setdefault(
        chromosome,
        {
            "length": 0,
            "chunks": Counter(),
            "A": 0,
            "C": 0,
            "G": 0,
            "T": 0,
            "N": 0,
            "invalid_symbols_mapped_to_N": 0,
            "excluded_low_quality_chunks": 0,
            "discarded_tail_bp": 0,
        },
    )

    item["length"] += length

    for base in "ACGTN":
        item[base] += stats[base]

    item["invalid_symbols_mapped_to_N"] += (
        stats["invalid_symbols_mapped_to_N"]
    )

    # Divide each chromosome record into contiguous genomic regions.
    train_end = int(length * 0.80)
    validation_end = int(length * 0.90)

    regions = [
        ("train", 0, max(0, train_end - gap_bp)),
        (
            "validation",
            min(length, train_end + gap_bp),
            max(0, validation_end - gap_bp),
        ),
        (
            "test",
            min(length, validation_end + gap_bp),
            length,
        ),
    ]

    for split, region_start, region_end in regions:
        if region_end <= region_start:
            continue

        position = region_start
        last_end = region_start

        while position + chunk_size <= region_end:
            chunk = sequence[position:position + chunk_size]
            _, chunk_stats = normalize_sequence(chunk)

            if chunk_stats["valid_fraction"] >= min_valid_fraction:
                write_chunk(
                    handles[split],
                    chromosome,
                    header,
                    chunk,
                    position,
                    position + chunk_size,
                    split,
                    chunk_stats,
                )
                item["chunks"][split] += 1
            else:
                item["excluded_low_quality_chunks"] += 1

            last_end = position + chunk_size
            position += stride

        item["discarded_tail_bp"] += max(
            0, region_end - last_end
        )

    print(
        f"[OK] {chromosome}: {length:,} bp; "
        f"N={stats['n_fraction']:.2%}; "
        f"valid={stats['valid_fraction']:.2%}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare GRCh38 DNA chunks for GenomeGPT."
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path(
            r"E:\genomeGPT\genomeData\GRCh38"
            r"\GCF_000001405.40_genomic.fna.gz"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/dna"),
    )
    parser.add_argument(
        "--chromosomes",
        nargs="+",
        default=["chr22"],
        help="Example: --chromosomes chr22 or chr1 chr2 chr22",
    )
    parser.add_argument("--chunk-size", type=int, default=6144)
    parser.add_argument("--stride", type=int, default=6144)
    parser.add_argument("--gap-bp", type=int, default=6144)
    parser.add_argument("--min-valid-fraction", type=float, default=0.90)

    args = parser.parse_args()

    if args.chunk_size <= 0 or args.stride <= 0:
        raise ValueError("chunk-size and stride must be positive")

    if args.gap_bp < 0:
        raise ValueError("gap-bp cannot be negative")

    if not 0.0 <= args.min_valid_fraction <= 1.0:
        raise ValueError("min-valid-fraction must be between 0 and 1")

    if not args.input.exists():
        raise FileNotFoundError(args.input)

    selected = {c.lower() for c in args.chromosomes}
    args.output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        split: args.output_dir / f"{split}.jsonl"
        for split in ("train", "validation", "test")
    }

    qc = {
        "assembly": "GRCh38.p14",
        "assembly_accession": "GCF_000001405.40",
        "input": str(args.input),
        "chunk_size": args.chunk_size,
        "stride": args.stride,
        "gap_bp": args.gap_bp,
        "min_valid_fraction": args.min_valid_fraction,
        "selected_chromosomes": sorted(selected),
        "excluded_unrecognized_records": 0,
        "chromosomes": {},
    }

    with (
        paths["train"].open("w", encoding="utf-8") as train_file,
        paths["validation"].open("w", encoding="utf-8") as val_file,
        paths["test"].open("w", encoding="utf-8") as test_file,
    ):
        handles = {
            "train": train_file,
            "validation": val_file,
            "test": test_file,
        }

        for header, raw_sequence in parse_fasta(args.input):
            chromosome = identify_chromosome(header)

            if chromosome is None or chromosome.lower() not in selected:
                qc["excluded_unrecognized_records"] += (
                    1 if chromosome is None else 0
                )
                continue

            process_record(
                header=header,
                raw_sequence=raw_sequence,
                handles=handles,
                qc=qc,
                chunk_size=args.chunk_size,
                stride=args.stride,
                gap_bp=args.gap_bp,
                min_valid_fraction=args.min_valid_fraction,
            )

    # Convert Counter objects to JSON-compatible dictionaries.
    for item in qc["chromosomes"].values():
        item["chunks"] = dict(item["chunks"])

    qc_path = args.output_dir / "chromosome_qc.json"
    qc_path.write_text(
        json.dumps(qc, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n[COMPLETE]")
    for split, path in paths.items():
        print(f"{split}: {path} ({path.stat().st_size:,} bytes)")
    print(f"QC: {qc_path}")


if __name__ == "__main__":
    main()