from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any

from .graph import BioEntityType, BioKnowledgeGraph, ExternalIdentifier


@dataclass(frozen=True)
class EntityMatchCandidate:
    """An exact shared-identifier match; deliberately not an entity merge."""
    entity_type: str
    entity_ids: tuple[str, str]
    shared_identifiers: tuple[tuple[str, str], ...]
    evidence_context: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class IdentifierConflict:
    namespace: str
    value: str
    entity_ids: tuple[str, ...]
    entity_types: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class ReconciliationReport:
    entities_examined: int
    identifiers_examined: int
    match_candidates: tuple[EntityMatchCandidate, ...]
    conflicts: tuple[IdentifierConflict, ...]
    unmatched_entities: tuple[str, ...]

    @property
    def candidate_count(self) -> int:
        return len(self.match_candidates)

    @property
    def conflict_count(self) -> int:
        return len(self.conflicts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "entities_examined": self.entities_examined,
            "identifiers_examined": self.identifiers_examined,
            "candidate_count": self.candidate_count,
            "conflict_count": self.conflict_count,
            "match_candidates": [asdict(item) for item in self.match_candidates],
            "conflicts": [asdict(item) for item in self.conflicts],
            "unmatched_entities": list(self.unmatched_entities),
            "policy": {
                "matching": "Exact namespace-and-value equality within the same entity type.",
                "automatic_merge": False,
                "name_or_synonym_matching": False,
                "ambiguous_identifiers": "Reported as conflicts and excluded from candidates.",
            },
        }


def reconcile_entities(graph: BioKnowledgeGraph) -> ReconciliationReport:
    """Find auditable exact-ID candidates without mutating or merging the graph.

    An identifier shared by exactly two entities of the same type becomes a
    candidate. Identifiers shared by multiple entities or across entity types
    are reported as conflicts. Names and synonyms are never used as keys.
    """
    if not isinstance(graph, BioKnowledgeGraph):
        raise TypeError("graph must be a BioKnowledgeGraph.")

    index: dict[tuple[str, str], set[str]] = defaultdict(set)
    identifier_count = 0
    for entity in graph.entities.values():
        for identifier in entity.identifiers:
            index[(identifier.namespace, identifier.value)].add(entity.entity_id)
            identifier_count += 1

    def entity_order_key(entity_id: str) -> tuple[tuple[tuple[str, str], ...], str]:
        """Order entities by their declared identifier sequence, then ID.

        This keeps candidate orientation stable and independent of the
        lexical spelling of internal entity IDs (for example, NCBI before
        Ensembl when the source-native identifier is declared first).
        """
        entity = graph.entities[entity_id]
        identifiers = tuple(
            (identifier.namespace, identifier.value)
            for identifier in entity.identifiers
        )
        return identifiers, entity_id

    pair_identifiers: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    conflicts: list[IdentifierConflict] = []
    conflicted_entities: set[str] = set()

    for (namespace, value), entity_ids_set in sorted(index.items()):
        entity_ids = tuple(sorted(entity_ids_set, key=entity_order_key))
        if len(entity_ids) < 2:
            continue
        entity_types = tuple(sorted({graph.entities[eid].entity_type.value for eid in entity_ids}))
        if len(entity_ids) > 2:
            reason = "identifier_shared_by_more_than_two_entities"
        elif len(entity_types) != 1:
            reason = "identifier_shared_across_entity_types"
        else:
            pair_identifiers[(entity_ids[0], entity_ids[1])].add((namespace, value))
            continue
        conflicts.append(IdentifierConflict(namespace, value, entity_ids, entity_types, reason))
        conflicted_entities.update(entity_ids)

    candidates: list[EntityMatchCandidate] = []
    matched_entities: set[str] = set()
    for (left_id, right_id), identifiers in sorted(pair_identifiers.items()):
        if left_id in conflicted_entities or right_id in conflicted_entities:
            continue
        left = graph.entities[left_id]
        right = graph.entities[right_id]
        if left.entity_type != right.entity_type:
            continue
        evidence_context = []
        for entity_id in (left_id, right_id):
            for relation in graph.relations_for(entity_id):
                for evidence in relation.evidence:
                    item = asdict(evidence)
                    item["related_entity_id"] = entity_id
                    item["relation_id"] = relation.relation_id
                    if item not in evidence_context:
                        evidence_context.append(item)
        evidence_context.sort(key=lambda item: (
            item["related_entity_id"], item["relation_id"],
            item["source_database"], item["source_record_id"],
        ))
        candidates.append(EntityMatchCandidate(
            entity_type=left.entity_type.value,
            entity_ids=(left_id, right_id),
            shared_identifiers=tuple(sorted(identifiers)),
            evidence_context=tuple(evidence_context),
        ))
        matched_entities.update((left_id, right_id))

    unmatched = tuple(sorted(set(graph.entities) - matched_entities - conflicted_entities))
    return ReconciliationReport(
        entities_examined=len(graph.entities),
        identifiers_examined=identifier_count,
        match_candidates=tuple(candidates),
        conflicts=tuple(conflicts),
        unmatched_entities=unmatched,
    )
