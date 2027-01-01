from __future__ import annotations

import argparse
import json
from pathlib import Path

from genome_knowledge.alignment_readiness import audit_real_data_alignment_readiness


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read-only structural audit of real multimodal alignment readiness."
    )
    parser.add_argument("--alignment", required=True, type=Path, help="Materialized alignment JSONL.")
    parser.add_argument("--graph", required=True, type=Path, help="Evidence-backed graph JSON.")
    parser.add_argument("--bindings", required=True, type=Path, help="Explicit record/entity bindings JSONL.")
    for modality in ("dna", "rna", "protein", "text"):
        parser.add_argument(f"--{modality}-records", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path, help="Output JSON report.")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Target pair-aware contrastive batch size (minimum 2).")
    parser.add_argument("--strict", action="store_true",
                        help="Exit with status 2 when structural blockers are found.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report = audit_real_data_alignment_readiness(
        alignment_path=args.alignment,
        graph_path=args.graph,
        bindings_path=args.bindings,
        record_paths={
            "dna": args.dna_records, "rna": args.rna_records,
            "protein": args.protein_records, "text": args.text_records,
        },
        batch_size=args.batch_size,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "status": report["status"],
        "summary": report["summary"],
        "alignment": report["alignment"],
        "report_path": str(args.report),
    }, indent=2, ensure_ascii=False))
    return 2 if args.strict and report["summary"]["blocker_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
