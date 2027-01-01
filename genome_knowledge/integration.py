from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .graph import BioEntityType, BioKnowledgeGraph
from .reconciliation import ReconciliationReport, reconcile_entities


@dataclass(frozen=True)
class IntegrationGroup:
    """A reviewable group of source entities; never a merged graph entity."""

    group_id: str
    entity_type: str
    member_entity_ids: tuple[str, ...]
    shared_identifiers: tuple[tuple[str, str], ...]
    evidence_context: tuple[dict[str, Any], ...]
    metadata_differences: tuple[str, ...]


@dataclass(frozen=True)
class GraphIntegrationPlan:
    """Deterministic, non-mutating plan for human-reviewed entity integration."""

    entities_examined: int
    candidate_groups: tuple[IntegrationGroup, ...]
    identifier_conflicts: tuple[dict[str, Any], ...]
    unmatched_entities: tuple[str, ...]
    excluded_candidate_count: int

    @property
    def candidate_group_count(self) -> int:
        return len(self.candidate_groups)

    @property
    def conflict_count(self) -> int:
        return len(self.identifier_conflicts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "entities_examined": self.entities_examined,
            "candidate_group_count": self.candidate_group_count,
            "conflict_count": self.conflict_count,
            "excluded_candidate_count": self.excluded_candidate_count,
            "candidate_groups": [asdict(item) for item in self.candidate_groups],
            "identifier_conflicts": list(self.identifier_conflicts),
            "unmatched_entities": list(self.unmatched_entities),
            "policy": {
                "automatic_merge": False,
                "canonical_entity_id_assignment": False,
                "identifier_rewriting": False,
                "source_graph_mutation": False,
                "candidate_groups_require_review": True,
                "matching_basis": "Exact namespace-qualified identifiers from reconciliation candidates only.",
                "metadata_differences": "Reported for review; no source value is overwritten.",
            },
        }


def _metadata_differences(graph: BioKnowledgeGraph, entity_ids: tuple[str, ...]) -> tuple[str, ...]:
    entities = [graph.entities[item] for item in entity_ids]
    fields = ("preferred_name", "synonyms", "attributes")
    differences: list[str] = []
    for field in fields:
        values = [getattr(entity, field) for entity in entities]
        if field == "synonyms":
            values = [tuple(sorted(set(value))) for value in values]
        if any(value != values[0] for value in values[1:]):
            differences.append(field)
    # Keep the report independent of implementation field declaration order.
    return tuple(sorted(differences))


def plan_graph_integration(
    graph: BioKnowledgeGraph,
    reconciliation: ReconciliationReport | None = None,
) -> GraphIntegrationPlan:
    """Create review groups from exact-ID candidates without merging any entities.

    The planner intentionally does not infer transitive identity. If a source
    entity occurs in more than one candidate pair, all such pairs are excluded
    and reported as an unresolved overlap instead of being unioned.
    """
    if not isinstance(graph, BioKnowledgeGraph):
        raise TypeError("graph must be a BioKnowledgeGraph.")
    report = reconciliation if reconciliation is not None else reconcile_entities(graph)
    if not isinstance(report, ReconciliationReport):
        raise TypeError("reconciliation must be a ReconciliationReport.")

    valid_candidates = []
    candidate_membership: dict[str, int] = {}
    for candidate in report.match_candidates:
        if len(candidate.entity_ids) != 2:
            raise ValueError("Each reconciliation candidate must contain exactly two entity IDs.")
        left_id, right_id = candidate.entity_ids
        if left_id not in graph.entities or right_id not in graph.entities:
            raise ValueError("Reconciliation candidate references an entity absent from the graph.")
        left, right = graph.entities[left_id], graph.entities[right_id]
        if left.entity_type != right.entity_type or left.entity_type.value != candidate.entity_type:
            raise ValueError("Reconciliation candidate entity types do not match the graph.")
        valid_candidates.append(candidate)
        candidate_membership[left_id] = candidate_membership.get(left_id, 0) + 1
        candidate_membership[right_id] = candidate_membership.get(right_id, 0) + 1

    overlapping = {
        entity_id for entity_id, count in candidate_membership.items() if count > 1
    }
    groups: list[IntegrationGroup] = []
    excluded_count = 0
    grouped_entities: set[str] = set()
    for candidate in valid_candidates:
        member_ids = tuple(sorted(candidate.entity_ids))
        if any(item in overlapping for item in member_ids):
            excluded_count += 1
            continue
        if any(item in grouped_entities for item in member_ids):
            excluded_count += 1
            continue
        grouped_entities.update(member_ids)
        group_id = "candidate:" + "|".join(member_ids)
        groups.append(IntegrationGroup(
            group_id=group_id,
            entity_type=candidate.entity_type,
            member_entity_ids=member_ids,
            shared_identifiers=tuple(sorted(candidate.shared_identifiers)),
            evidence_context=tuple(candidate.evidence_context),
            metadata_differences=_metadata_differences(graph, member_ids),
        ))

    conflicts = [asdict(item) for item in report.conflicts]
    if overlapping:
        conflicts.append({
            "reason": "entity_appears_in_multiple_candidate_pairs",
            "entity_ids": sorted(overlapping),
            "entity_types": sorted({graph.entities[item].entity_type.value for item in overlapping}),
        })
    conflicts.sort(key=lambda item: (item.get("reason", ""), repr(item.get("entity_ids", []))))
    unmatched = tuple(sorted(
        set(graph.entities) - grouped_entities - overlapping
        - {entity_id for conflict in report.conflicts for entity_id in conflict.entity_ids}
    ))
    return GraphIntegrationPlan(
        entities_examined=len(graph.entities),
        candidate_groups=tuple(sorted(groups, key=lambda item: item.group_id)),
        identifier_conflicts=tuple(conflicts),
        unmatched_entities=unmatched,
        excluded_candidate_count=excluded_count,
    )
