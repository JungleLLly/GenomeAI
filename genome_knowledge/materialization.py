from __future__ import annotations

from dataclasses import asdict
import hashlib
from typing import Any, Mapping

from .graph import BioEntity, BioKnowledgeGraph, BioRelation
from .integration import GraphIntegrationPlan, plan_graph_integration


_ALLOWED_OVERRIDES = {"preferred_name", "synonyms", "attributes"}


def materialize_graph(
    graph: BioKnowledgeGraph,
    decisions: Mapping[str, Any],
) -> tuple[BioKnowledgeGraph, dict[str, Any]]:
    """Materialize only explicitly approved groups and return an audit manifest.

    Every candidate group must be explicitly approved or rejected. Approved
    groups require a reviewer-selected canonical ID that is one of the source
    member IDs. Conflicting metadata requires an explicit field override.
    The source graph is never mutated.
    """
    if not isinstance(graph, BioKnowledgeGraph):
        raise TypeError("graph must be a BioKnowledgeGraph.")
    if not isinstance(decisions, Mapping):
        raise TypeError("decisions must be a mapping.")
    if decisions.get("schema_version") != "1.0":
        raise ValueError("decisions schema_version must be '1.0'.")

    plan = plan_graph_integration(graph)
    approved_items = decisions.get("approved_groups", ())
    rejected_ids = decisions.get("rejected_group_ids", ())
    if not isinstance(approved_items, (list, tuple)) or not isinstance(rejected_ids, (list, tuple)):
        raise TypeError("approved_groups and rejected_group_ids must be arrays.")

    plan_groups = {group.group_id: group for group in plan.candidate_groups}
    approved: dict[str, Mapping[str, Any]] = {}
    for item in approved_items:
        if not isinstance(item, Mapping):
            raise TypeError("Each approved group decision must be an object.")
        group_id = item.get("group_id")
        if not isinstance(group_id, str) or group_id not in plan_groups:
            raise ValueError(f"Unknown integration candidate group: {group_id!r}.")
        if group_id in approved:
            raise ValueError(f"Duplicate decision for candidate group {group_id!r}.")
        approved[group_id] = item

    rejected = set()
    for group_id in rejected_ids:
        if not isinstance(group_id, str) or group_id not in plan_groups:
            raise ValueError(f"Unknown rejected candidate group: {group_id!r}.")
        if group_id in rejected:
            raise ValueError(f"Duplicate rejected group ID: {group_id!r}.")
        rejected.add(group_id)

    if set(approved) & rejected:
        raise ValueError("A candidate group cannot be both approved and rejected.")
    undecided = set(plan_groups) - set(approved) - rejected
    if undecided:
        raise ValueError(f"Every candidate group needs an explicit decision: {sorted(undecided)}.")

    entity_map = {entity_id: entity_id for entity_id in graph.entities}
    merged_entities: dict[str, BioEntity] = {}
    source_entity_audit: dict[str, list[dict[str, Any]]] = {}
    approved_audit = []

    for group_id, decision in sorted(approved.items()):
        group = plan_groups[group_id]
        member_ids = tuple(sorted(decision.get("member_entity_ids", ())))
        if member_ids != group.member_entity_ids:
            raise ValueError(f"Approved members do not exactly match candidate group {group_id!r}.")
        canonical_id = decision.get("canonical_entity_id")
        if canonical_id not in member_ids:
            raise ValueError("canonical_entity_id must be one of the approved source member IDs.")
        overrides = decision.get("metadata_overrides", {})
        if not isinstance(overrides, Mapping):
            raise TypeError("metadata_overrides must be an object.")
        unknown = set(overrides) - _ALLOWED_OVERRIDES
        if unknown:
            raise ValueError(f"Unsupported metadata override fields: {sorted(unknown)}.")
        missing = set(group.metadata_differences) - set(overrides)
        if missing:
            raise ValueError(
                f"Metadata conflicts require explicit overrides for {group_id!r}: {sorted(missing)}."
            )

        members = [graph.entities[item] for item in member_ids]
        canonical = graph.entities[canonical_id]
        identifiers = tuple(sorted(
            {identifier for entity in members for identifier in entity.identifiers},
            key=lambda item: (item.namespace, item.value),
        ))
        synonyms = tuple(sorted({value for entity in members for value in entity.synonyms}))
        attributes: dict[str, Any] = {}
        for entity in members:
            for key, value in entity.attributes.items():
                if key in attributes and attributes[key] != value:
                    # A complete attributes override is mandatory when values conflict.
                    continue
                attributes[key] = value

        preferred_name = canonical.preferred_name
        if "preferred_name" in overrides:
            preferred_name = overrides["preferred_name"]
            if preferred_name is not None and not isinstance(preferred_name, str):
                raise TypeError("preferred_name override must be a string or null.")
        if "synonyms" in overrides:
            value = overrides["synonyms"]
            if not isinstance(value, (list, tuple)) or any(not isinstance(x, str) for x in value):
                raise TypeError("synonyms override must be an array of strings.")
            synonyms = tuple(sorted(set(value)))
        if "attributes" in overrides:
            value = overrides["attributes"]
            if not isinstance(value, Mapping):
                raise TypeError("attributes override must be an object.")
            attributes = dict(value)

        merged_entities[canonical_id] = BioEntity(
            entity_id=canonical_id,
            entity_type=canonical.entity_type,
            identifiers=identifiers,
            preferred_name=preferred_name,
            synonyms=synonyms,
            attributes=attributes,
        )
        for member_id in member_ids:
            entity_map[member_id] = canonical_id
        source_entity_audit[group_id] = [
            {
                "entity_id": item.entity_id,
                "entity_type": item.entity_type.value,
                "identifiers": [asdict(x) for x in item.identifiers],
                "preferred_name": item.preferred_name,
                "synonyms": list(item.synonyms),
                "attributes": dict(item.attributes),
            }
            for item in members
        ]
        approved_audit.append({
            "group_id": group_id,
            "canonical_entity_id": canonical_id,
            "member_entity_ids": list(member_ids),
            "shared_identifiers": [list(item) for item in group.shared_identifiers],
            "metadata_overrides": dict(overrides),
        })

    output_entities = []
    for entity_id, entity in sorted(graph.entities.items()):
        mapped_id = entity_map[entity_id]
        if mapped_id in merged_entities:
            continue
        output_entities.append(entity)
    output_entities.extend(merged_entities.values())

    output_graph = BioKnowledgeGraph(output_entities)
    suppressed_self_relations = []
    remapped_relations = []
    for relation in sorted(graph.relations.values(), key=lambda item: item.relation_id):
        source_id = entity_map[relation.source_id]
        target_id = entity_map[relation.target_id]
        if source_id == target_id:
            suppressed_self_relations.append({
                "source_relation_id": relation.relation_id,
                "relation_type": relation.relation_type.value,
                "original_source_id": relation.source_id,
                "original_target_id": relation.target_id,
                "reason": "endpoint_entities_materialized_to_same_canonical_entity",
                "evidence": [asdict(item) for item in relation.evidence],
            })
            continue
        relation_id = relation.relation_id
        qualifiers = dict(relation.qualifiers)
        if source_id != relation.source_id or target_id != relation.target_id:
            digest = hashlib.sha256(
                f"{relation.relation_id}|{source_id}|{target_id}".encode("utf-8")
            ).hexdigest()[:24]
            relation_id = f"materialized:{digest}"
            qualifiers["source_relation_id"] = relation.relation_id
        output_graph.add_relation(BioRelation(
            relation_id=relation_id,
            relation_type=relation.relation_type,
            source_id=source_id,
            target_id=target_id,
            evidence=relation.evidence,
            qualifiers=qualifiers,
        ))
        if relation_id != relation.relation_id:
            remapped_relations.append({
                "source_relation_id": relation.relation_id,
                "materialized_relation_id": relation_id,
                "source_id": source_id,
                "target_id": target_id,
            })

    audit = {
        "schema_version": "1.0",
        "policy": {
            "automatic_merge": False,
            "canonical_id_must_be_reviewer_selected_member": True,
            "identifier_rewriting": False,
            "source_graph_mutation": False,
            "metadata_conflicts_require_explicit_overrides": True,
            "relation_evidence_preserved": True,
            "self_relations_created_by_merge": "Suppressed and recorded in suppressed_self_relations.",
        },
        "source_entity_to_canonical_entity": dict(sorted(entity_map.items())),
        "approved_groups": approved_audit,
        "rejected_group_ids": sorted(rejected),
        "source_entities_by_approved_group": source_entity_audit,
        "remapped_relations": remapped_relations,
        "suppressed_self_relations": suppressed_self_relations,
        "source_entity_count": len(graph.entities),
        "materialized_entity_count": len(output_graph.entities),
        "source_relation_count": len(graph.relations),
        "materialized_relation_count": len(output_graph.relations),
    }
    return output_graph, audit
