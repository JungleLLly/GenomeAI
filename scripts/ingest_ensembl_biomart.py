from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path

from genome_knowledge.ensembl import ingest_ensembl_biomart


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Import a local Ensembl BioMart TSV/TSV.GZ export.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--release", required=True)
    parser.add_argument("--retrieved-at", default=None)
    parser.add_argument("--source-url", default=None)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--report", type=Path, default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    kwargs = {"release": args.release,
              "retrieved_at": args.retrieved_at or datetime.now(timezone.utc).isoformat()}
    if args.source_url:
        kwargs["source_url"] = args.source_url
    graph, report = ingest_ensembl_biomart(args.input, **kwargs)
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
