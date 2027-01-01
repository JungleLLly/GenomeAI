from __future__ import annotations

import argparse
import json
from pathlib import Path

from genome_knowledge.graph import BioEntity, BioKnowledgeGraph
from genome_knowledge.integration import plan_graph_integration


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create a reviewable cross-database integration plan without merging distinct entities."
    )
    parser.add_argument(
        "--input", action="append", required=True, type=Path,
        help="Input knowledge graph JSON; repeat for multiple source snapshots.",
    )
    parser.add_argument("--output", required=True, type=Path, help="Output integration plan JSON.")
    return parser


def _coalesce_same_stable_entity(existing: BioEntity, incoming: BioEntity) -> BioEntity:
    """Coalesce repeated records for the exact same stable entity ID only.

    This handles entities emitted by multiple source adapters (for example,
    an NCBI Gene record appearing in both NCBI and Reactome snapshots). It
    never coalesces distinct entity IDs based on cross-database identifiers.
    """
    if existing.entity_type != incoming.entity_type:
        raise ValueError(f"Conflicting entity types for stable entity ID {existing.entity_id!r}.")
    shared = set(existing.identifiers) & set(incoming.identifiers)
    if not shared:
        raise ValueError(
            f"Duplicate entity ID {existing.entity_id!r} has no exact shared external identifier."
        )

    if (existing.preferred_name and incoming.preferred_name
            and existing.preferred_name != incoming.preferred_name):
        raise ValueError(
            f"Conflicting preferred names for stable entity ID {existing.entity_id!r}: "
            f"{existing.preferred_name!r} vs {incoming.preferred_name!r}."
        )
    attributes = dict(existing.attributes)
    for key, value in incoming.attributes.items():
        if key in attributes and attributes[key] != value:
            raise ValueError(
                f"Conflicting attribute {key!r} for stable entity ID {existing.entity_id!r}."
            )
        attributes[key] = value
    return BioEntity(
        entity_id=existing.entity_id,
        entity_type=existing.entity_type,
        identifiers=tuple(sorted(
            set(existing.identifiers) | set(incoming.identifiers),
            key=lambda item: (item.namespace, item.value),
        )),
        preferred_name=existing.preferred_name or incoming.preferred_name,
        synonyms=tuple(sorted(set(existing.synonyms) | set(incoming.synonyms))),
        attributes=attributes,
    )


def load_combined_graph(paths: list[Path]) -> BioKnowledgeGraph:
    entities = {}
    relations = {}
    for path in paths:
        graph = BioKnowledgeGraph.from_json(path.read_text(encoding="utf-8"))
        for entity_id, entity in graph.entities.items():
            if entity_id in entities:
                entities[entity_id] = _coalesce_same_stable_entity(entities[entity_id], entity)
            else:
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
