from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path

from genome_knowledge.ncbi import ingest_ncbi_gene_files


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Import NCBI Gene and gene2ensembl TSV files into GenomeAI knowledge graph JSON."
    )
    parser.add_argument("--gene-info", required=True, type=Path)
    parser.add_argument("--gene2ensembl", required=True, type=Path)
    parser.add_argument("--tax-id", default="9606")
    parser.add_argument("--release", default=None)
    parser.add_argument("--retrieved-at", default=None)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", type=Path, default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    retrieved_at = args.retrieved_at or datetime.now(timezone.utc).isoformat()
    graph, report = ingest_ncbi_gene_files(
        args.gene_info,
        args.gene2ensembl,
        tax_id=args.tax_id,
        release=args.release,
        retrieved_at=retrieved_at,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(graph.to_json() + "\n", encoding="utf-8")
    report_path = args.report or args.output.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(asdict(report), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "graph_output": str(args.output),
        "report_output": str(report_path),
        **asdict(report),
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
