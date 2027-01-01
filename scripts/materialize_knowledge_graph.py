from __future__ import annotations

import argparse
import json
from pathlib import Path

from genome_knowledge.graph import BioKnowledgeGraph
from genome_knowledge.materialization import materialize_graph


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Materialize explicitly approved knowledge-graph integration decisions."
    )
    parser.add_argument("--input", required=True, type=Path, help="Combined source graph JSON.")
    parser.add_argument("--decisions", required=True, type=Path, help="Human-reviewed decisions JSON.")
    parser.add_argument("--output", required=True, type=Path, help="Materialized graph JSON.")
    parser.add_argument("--audit-output", required=True, type=Path, help="Integration audit manifest JSON.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    graph = BioKnowledgeGraph.from_json(args.input.read_text(encoding="utf-8"))
    decisions = json.loads(args.decisions.read_text(encoding="utf-8"))
    materialized, audit = materialize_graph(graph, decisions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(materialized.to_json() + "\n", encoding="utf-8")
    args.audit_output.write_text(
        json.dumps(audit, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "graph_output": str(args.output),
        "audit_output": str(args.audit_output),
        "source_entity_count": audit["source_entity_count"],
        "materialized_entity_count": audit["materialized_entity_count"],
        "source_relation_count": audit["source_relation_count"],
        "materialized_relation_count": audit["materialized_relation_count"],
        "approved_group_count": len(audit["approved_groups"]),
        "rejected_group_count": len(audit["rejected_group_ids"]),
        "suppressed_self_relation_count": len(audit["suppressed_self_relations"]),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
