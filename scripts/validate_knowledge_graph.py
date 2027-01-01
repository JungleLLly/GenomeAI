from __future__ import annotations

import argparse
import json
from pathlib import Path

from genome_knowledge.graph import BioKnowledgeGraph
from genome_knowledge.validation import validate_graph_integrity


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate biological knowledge-graph integrity and optional materialization audit."
    )
    parser.add_argument("--input", required=True, type=Path, help="Knowledge graph JSON.")
    parser.add_argument("--audit", type=Path, help="Optional materialization audit manifest JSON.")
    parser.add_argument("--report-output", type=Path, help="Optional path for the validation report JSON.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    graph = BioKnowledgeGraph.from_json(args.input.read_text(encoding="utf-8"))
    audit = json.loads(args.audit.read_text(encoding="utf-8")) if args.audit else None
    report = validate_graph_integrity(graph, audit)
    rendered = json.dumps(report.to_dict(), indent=2, sort_keys=True, ensure_ascii=False)
    if args.report_output:
        args.report_output.parent.mkdir(parents=True, exist_ok=True)
        args.report_output.write_text(rendered + "\\n", encoding="utf-8")
    print(rendered)
    return 0 if report.valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
