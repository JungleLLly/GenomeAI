from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path

from genome_knowledge.reactome import ingest_reactome_files


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Import local Reactome pathway metadata and mappings.")
    parser.add_argument("--pathways", required=True, type=Path)
    parser.add_argument("--ncbi-mapping", type=Path, default=None)
    parser.add_argument("--uniprot-mapping", type=Path, default=None)
    parser.add_argument("--species", default="Homo sapiens")
    parser.add_argument("--release", required=True)
    parser.add_argument("--retrieved-at", default=None)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", type=Path, default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    graph, report = ingest_reactome_files(
        args.pathways,
        ncbi_mapping=args.ncbi_mapping,
        uniprot_mapping=args.uniprot_mapping,
        species=args.species,
        release=args.release,
        retrieved_at=args.retrieved_at or datetime.now(timezone.utc).isoformat(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(graph.to_json() + "\n", encoding="utf-8")
    report_path = args.report or args.output.with_suffix(".report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(asdict(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"graph_output": str(args.output), "report_output": str(report_path),
                      **asdict(report)}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
