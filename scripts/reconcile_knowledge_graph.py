from __future__ import annotations

import argparse
import json
from pathlib import Path

from genome_knowledge.graph import BioKnowledgeGraph
from genome_knowledge.reconciliation import reconcile_entities


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit exact cross-database identifier matches without merging entities."
    )
    parser.add_argument("--input", action="append", required=True, type=Path,
                        help="Input knowledge graph JSON; repeat for multiple source graphs.")
    parser.add_argument("--output", required=True, type=Path,
                        help="Path for the reconciliation audit report JSON.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    entities = {}
    relations = {}
    for path in args.input:
        graph = BioKnowledgeGraph.from_json(path.read_text(encoding="utf-8"))
        for entity_id, entity in graph.entities.items():
            if entity_id in entities and entities[entity_id] != entity:
                raise ValueError(
                    f"Conflicting entity ID {entity_id!r} while loading {path}; "
                    "reconcile source snapshots before combining them."
                )
            entities[entity_id] = entity
        for relation_id, relation in graph.relations.items():
            if relation_id in relations and relations[relation_id] != relation:
                raise ValueError(
                    f"Conflicting relation ID {relation_id!r} while loading {path}."
                )
            relations[relation_id] = relation

    merged_graph = BioKnowledgeGraph(entities.values(), relations.values())
    report = reconcile_entities(merged_graph)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "entities_examined": report.entities_examined,
        "identifiers_examined": report.identifiers_examined,
        "candidate_count": report.candidate_count,
        "conflict_count": report.conflict_count,
        "unmatched_count": len(report.unmatched_entities),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
