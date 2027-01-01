from __future__ import annotations

import argparse
import json
from pathlib import Path

from genome_knowledge.alignment_materialization import materialize_real_data_alignment


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Materialize split-safe alignment examples from an evidence-backed graph and explicit bindings."
    )
    parser.add_argument("--graph", required=True, type=Path, help="Knowledge graph JSON.")
    parser.add_argument("--bindings", required=True, type=Path, help="Explicit record_id/modality/entity_id JSONL.")
    for modality in ("dna", "rna", "protein", "text"):
        parser.add_argument(f"--{modality}-records", required=True, type=Path,
                            help=f"Canonical {modality.upper()} JSONL.")
    parser.add_argument("--output", required=True, type=Path, help="Alignment examples JSONL.")
    parser.add_argument("--audit-output", type=Path, help="Audit report JSON (default: alignment_audit.json beside output).")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = materialize_real_data_alignment(
        graph_path=args.graph,
        bindings_path=args.bindings,
        record_paths={
            "dna": args.dna_records, "rna": args.rna_records,
            "protein": args.protein_records, "text": args.text_records,
        },
        output_path=args.output,
        audit_path=args.audit_output,
    )
    print(json.dumps({
        "output_path": report["output_path"],
        "audit_path": report["audit_path"],
        "alignment": report["alignment"],
        "records": report["records"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
