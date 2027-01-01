from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import Any

from .graph import (
    BioEntity, BioEntityType, BioKnowledgeGraph, BioRelation, BioRelationType,
)


@dataclass(frozen=True)
class TraversalPath:
    """One deterministic path; relation objects retain all evidence and qualifiers."""

    entities: tuple[BioEntity, ...]
    relations: tuple[BioRelation, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_ids": [item.entity_id for item in self.entities],
            "entities": [_entity_to_dict(item) for item in self.entities],
            "relations": [_relation_to_dict(item) for item in self.relations],
            "depth": len(self.relations),
        }


@dataclass(frozen=True)
class GraphTraversalResult:
    start_entity_id: str
    max_depth: int
    direction: str
    paths: tuple[TraversalPath, ...]

    @property
    def reached_entity_ids(self) -> tuple[str, ...]:
        return tuple(sorted({
            path.entities[-1].entity_id for path in self.paths
            if path.entities[-1].entity_id != self.start_entity_id
        }))

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_entity_id": self.start_entity_id,
            "max_depth": self.max_depth,
            "direction": self.direction,
            "path_count": len(self.paths),
            "reached_entity_ids": list(self.reached_entity_ids),
            "paths": [path.to_dict() for path in self.paths],
        }


def _entity_to_dict(entity: BioEntity) -> dict[str, Any]:
    return {
        "entity_id": entity.entity_id,
        "entity_type": entity.entity_type.value,
        "identifiers": [asdict(item) for item in entity.identifiers],
        "preferred_name": entity.preferred_name,
        "synonyms": list(entity.synonyms),
        "attributes": dict(entity.attributes),
    }


def _relation_to_dict(relation: BioRelation) -> dict[str, Any]:
    return {
        "relation_id": relation.relation_id,
        "relation_type": relation.relation_type.value,
        "source_id": relation.source_id,
        "target_id": relation.target_id,
        "evidence": [asdict(item) for item in relation.evidence],
        "qualifiers": dict(relation.qualifiers),
    }


def query_entities(
    graph: BioKnowledgeGraph,
    *,
    entity_type: BioEntityType | str | None = None,
    identifier_namespace: str | None = None,
    identifier_value: str | None = None,
    name_contains: str | None = None,
    limit: int = 100,
) -> tuple[BioEntity, ...]:
    """Filter entities by type, exact external identifier, and/or name substring.

    Identifier matching is exact and namespace-qualified. Name matching is
    case-insensitive and searches preferred names and synonyms; it is a
    discovery filter, never an entity reconciliation or merge key.
    """
    if not isinstance(graph, BioKnowledgeGraph):
        raise TypeError("graph must be a BioKnowledgeGraph.")
    if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
        raise ValueError("limit must be a positive integer.")
    if (identifier_namespace is None) != (identifier_value is None):
        raise ValueError("identifier_namespace and identifier_value must be provided together.")
    if identifier_namespace is not None and (
        not identifier_namespace.strip() or not identifier_value.strip()
    ):
        raise ValueError("Identifier namespace and value must be non-empty.")
    if name_contains is not None and not name_contains.strip():
        raise ValueError("name_contains must be non-empty when provided.")
    if entity_type is not None:
        entity_type = BioEntityType(entity_type)
    if entity_type is None and identifier_namespace is None and name_contains is None:
        raise ValueError("At least one entity filter must be provided.")

    needle = name_contains.casefold() if name_contains is not None else None
    matches: list[BioEntity] = []
    for entity in sorted(graph.entities.values(), key=lambda item: item.entity_id):
        if entity_type is not None and entity.entity_type != entity_type:
            continue
        if identifier_namespace is not None and not any(
            item.namespace == identifier_namespace and item.value == identifier_value
            for item in entity.identifiers
        ):
            continue
        if needle is not None:
            names = (entity.preferred_name or "", *entity.synonyms)
            if not any(needle in name.casefold() for name in names):
                continue
        matches.append(entity)
        if len(matches) >= limit:
            break
    return tuple(matches)


def traverse_graph(
    graph: BioKnowledgeGraph,
    start_entity_id: str,
    *,
    max_depth: int = 1,
    direction: str = "both",
    relation_types: tuple[BioRelationType | str, ...] | None = None,
    target_entity_types: tuple[BioEntityType | str, ...] | None = None,
    max_results: int = 100,
) -> GraphTraversalResult:
    """Breadth-first traversal returning shortest simple paths in stable order.

    direction is relative to each stored edge: outgoing follows source->target,
    incoming follows target->source, and both follows either direction. Each
    path is simple (no repeated entity); evidence remains attached to relations.
    """
    if not isinstance(graph, BioKnowledgeGraph):
        raise TypeError("graph must be a BioKnowledgeGraph.")
    if start_entity_id not in graph.entities:
        raise KeyError(start_entity_id)
    if not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth < 1:
        raise ValueError("max_depth must be a positive integer.")
    if direction not in {"outgoing", "incoming", "both"}:
        raise ValueError("direction must be 'outgoing', 'incoming', or 'both'.")
    if not isinstance(max_results, int) or isinstance(max_results, bool) or max_results < 1:
        raise ValueError("max_results must be a positive integer.")

    allowed_relations = (
        {BioRelationType(item) for item in relation_types}
        if relation_types is not None else None
    )
    allowed_targets = (
        {BioEntityType(item) for item in target_entity_types}
        if target_entity_types is not None else None
    )

    start = graph.entities[start_entity_id]
    queue = deque([(start, (start,), ())])
    paths: list[TraversalPath] = []
    while queue and len(paths) < max_results:
        current, entity_path, relation_path = queue.popleft()
        depth = len(relation_path)
        if depth >= max_depth:
            continue
        adjacent: list[tuple[BioRelation, BioEntity]] = []
        for relation in graph.relations.values():
            if allowed_relations is not None and relation.relation_type not in allowed_relations:
                continue
            if direction in {"outgoing", "both"} and relation.source_id == current.entity_id:
                adjacent.append((relation, graph.entities[relation.target_id]))
            if direction in {"incoming", "both"} and relation.target_id == current.entity_id:
                adjacent.append((relation, graph.entities[relation.source_id]))
        adjacent.sort(key=lambda pair: (pair[0].relation_id, pair[1].entity_id))
        for relation, neighbor in adjacent:
            if any(item.entity_id == neighbor.entity_id for item in entity_path):
                continue
            next_entities = (*entity_path, neighbor)
            next_relations = (*relation_path, relation)
            if allowed_targets is None or neighbor.entity_type in allowed_targets:
                paths.append(TraversalPath(next_entities, next_relations))
                if len(paths) >= max_results:
                    break
            if len(next_relations) < max_depth:
                queue.append((neighbor, next_entities, next_relations))

    paths.sort(key=lambda item: (
        len(item.relations),
        item.entities[-1].entity_id,
        tuple(relation.relation_id for relation in item.relations),
    ))
    return GraphTraversalResult(start_entity_id, max_depth, direction, tuple(paths[:max_results]))
