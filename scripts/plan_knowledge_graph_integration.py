from __future__ import annotations

import argparse
import json
from pathlib import Path

from genome_knowledge.graph import BioKnowledgeGraph
from genome_knowledge.integration import plan_graph_integration


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a reviewable cross-database integration plan without merging entities."
    )
    parser.add_argument(
        "--input", action="append", required=True, type=Path,
        help="Input knowledge graph JSON; repeat for multiple source snapshots.",
    )
    parser.add_argument("--output", required=True, type=Path, help="Output integration plan JSON.")
    return parser


def load_combined_graph(paths: list[Path]) -> BioKnowledgeGraph:
    entities = {}
    relations = {}
    for path in paths:
        graph = BioKnowledgeGraph.from_json(path.read_text(encoding="utf-8"))
        for entity_id, entity in graph.entities.items():
            if entity_id in entities and entities[entity_id] != entity:
                raise ValueError(
                    f"Conflicting entity ID {entity_id!r} while loading {path}; "
                    "source snapshots must be reconciled explicitly."
                )
            entities[entity_id] = entity
        for relation_id, relation in graph.relations.items():
            if relation_id in relations and relations[relation_id] != relation:
                raise ValueError(f"Conflicting relation ID {relation_id!r} while loading {path}.")
            relations[relation_id] = relation
    return BioKnowledgeGraph(entities.values(), relations.values())


def main() -> int:
    args = build_parser().parse_args()
    graph = load_combined_graph(args.input)
    plan = plan_graph_integration(graph)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(plan.to_dict(), indent=2, sort_keys=True, ensure_ascii=False) + "\\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "output": str(args.output),
        "entities_examined": plan.entities_examined,
        "candidate_group_count": plan.candidate_group_count,
        "conflict_count": plan.conflict_count,
        "excluded_candidate_count": plan.excluded_candidate_count,
        "unmatched_count": len(plan.unmatched_entities),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
