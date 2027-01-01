from __future__ import annotations

import argparse
import json
from pathlib import Path

from genome_data.conversion import convert_multimodal_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert legacy DNA/RNA/Protein JSONL and PubMed JSONL into canonical records."
    )
    for modality in ("dna", "rna", "protein", "text"):
        parser.add_argument(
            f"--{modality}-input", nargs="+", default=[], metavar="JSONL",
            help=f"One or more source {modality.upper()} JSONL files.",
        )
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/unified"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-text-chars", type=int, default=1)
    parser.add_argument("--sequence-source", default="GenomeAI legacy preparation")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = convert_multimodal_records(
        dna_inputs=args.dna_input, rna_inputs=args.rna_input,
        protein_inputs=args.protein_input, text_inputs=args.text_input,
        output_dir=args.output_dir, seed=args.seed,
        min_text_chars=args.min_text_chars, sequence_source=args.sequence_source,
    )
    print(json.dumps({
        "outputs": report["outputs"], "source_stats": report["source_stats"],
        "audit": report["audit"], "report_path": report["report_path"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
