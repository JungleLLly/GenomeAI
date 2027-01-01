from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .graph import (
    BioEntityType, BioKnowledgeGraph, BioRelationType,
)


_RELATION_ENDPOINTS = {
    BioRelationType.GENE_TRANSCRIPT: (BioEntityType.GENE, BioEntityType.TRANSCRIPT),
    BioRelationType.TRANSCRIPT_PROTEIN: (BioEntityType.TRANSCRIPT, BioEntityType.PROTEIN),
    BioRelationType.PROTEIN_DISEASE: (BioEntityType.PROTEIN, BioEntityType.DISEASE),
    BioRelationType.GENE_PATHWAY: (BioEntityType.GENE, BioEntityType.PATHWAY),
    BioRelationType.PROTEIN_PATHWAY: (BioEntityType.PROTEIN, BioEntityType.PATHWAY),
}


@dataclass(frozen=True)
class ValidationFinding:
    code: str
    severity: str
    message: str
    item_id: str | None = None


@dataclass(frozen=True)
class GraphIntegrityReport:
    valid: bool
    entity_count: int
    relation_count: int
    error_count: int
    warning_count: int
    findings: tuple[ValidationFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "valid": self.valid,
            "entity_count": self.entity_count,
            "relation_count": self.relation_count,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "findings": [asdict(item) for item in self.findings],
        }


def validate_graph_integrity(
    graph: BioKnowledgeGraph,
    audit_manifest: Mapping[str, Any] | None = None,
) -> GraphIntegrityReport:
    """Validate graph invariants and, optionally, a materialization audit manifest.

    This is a read-only audit. It deliberately does not repair, normalize, merge,
    or otherwise mutate the supplied graph or audit data.
    """
    if not isinstance(graph, BioKnowledgeGraph):
        raise TypeError("graph must be a BioKnowledgeGraph.")
    if audit_manifest is not None and not isinstance(audit_manifest, Mapping):
        raise TypeError("audit_manifest must be a mapping when provided.")

    findings: list[ValidationFinding] = []

    def add(code: str, message: str, item_id: str | None = None,
            severity: str = "error") -> None:
        findings.append(ValidationFinding(code, severity, message, item_id))

    for key, entity in sorted(graph.entities.items()):
        if key != entity.entity_id:
            add("entity_key_mismatch", "Entity dictionary key does not match entity_id.", key)
        try:
            entity_type = BioEntityType(entity.entity_type)
        except (TypeError, ValueError):
            add("invalid_entity_type", "Entity has an unsupported entity type.", key)
            continue
        if not entity.identifiers:
            add("entity_without_identifier", "Entity has no external identifiers.", key)
        seen_identifiers: set[tuple[str, str]] = set()
        for identifier in entity.identifiers:
            namespace = getattr(identifier, "namespace", None)
            value = getattr(identifier, "value", None)
            if not isinstance(namespace, str) or not namespace.strip() or not isinstance(value, str) or not value.strip():
                add("invalid_external_identifier", "External identifier namespace and value must be non-empty strings.", key)
                continue
            pair = (namespace, value)
            if pair in seen_identifiers:
                add("duplicate_external_identifier", "Entity contains a duplicate external identifier.", key)
            seen_identifiers.add(pair)

    for key, relation in sorted(graph.relations.items()):
        if key != relation.relation_id:
            add("relation_key_mismatch", "Relation dictionary key does not match relation_id.", key)
        try:
            relation_type = BioRelationType(relation.relation_type)
        except (TypeError, ValueError):
            add("invalid_relation_type", "Relation has an unsupported relation type.", key)
            continue
        source = graph.entities.get(relation.source_id)
        target = graph.entities.get(relation.target_id)
        if source is None or target is None:
            add("missing_relation_endpoint", "Relation references an entity absent from the graph.", key)
            continue
        if relation.source_id == relation.target_id:
            add("self_relation", "Self-relations are not permitted.", key)
        expected_source, expected_target = _RELATION_ENDPOINTS[relation_type]
        if source.entity_type != expected_source or target.entity_type != expected_target:
            add("relation_endpoint_type_mismatch", "Relation endpoint entity types do not match the relation contract.", key)
        if not relation.evidence:
            add("relation_without_evidence", "Relation has no evidence references.", key)
        for evidence in relation.evidence:
            database = getattr(evidence, "source_database", None)
            record_id = getattr(evidence, "source_record_id", None)
            locator = any(getattr(evidence, name, None) for name in ("source_url", "pmid", "doi"))
            if not isinstance(database, str) or not database.strip() or not isinstance(record_id, str) or not record_id.strip() or not locator:
                add("invalid_relation_evidence", "Evidence must include source database, record ID, and a traceable locator.", key)

    if audit_manifest is not None:
        _validate_audit_manifest(graph, audit_manifest, add)

    findings.sort(key=lambda item: (item.severity, item.code, item.item_id or "", item.message))
    errors = sum(item.severity == "error" for item in findings)
    warnings = sum(item.severity == "warning" for item in findings)
    return GraphIntegrityReport(
        valid=errors == 0,
        entity_count=len(graph.entities),
        relation_count=len(graph.relations),
        error_count=errors,
        warning_count=warnings,
        findings=tuple(findings),
    )


def _validate_audit_manifest(graph: BioKnowledgeGraph, audit: Mapping[str, Any], add) -> None:
    if audit.get("schema_version") != "1.0":
        add("unsupported_audit_schema", "Audit manifest schema_version must be '1.0'.")
        return

    mapping = audit.get("source_entity_to_canonical_entity")
    if not isinstance(mapping, Mapping):
        add("invalid_entity_mapping", "Audit source_entity_to_canonical_entity must be an object.")
        mapping = {}
    for source_id, target_id in mapping.items():
        if not isinstance(source_id, str) or not isinstance(target_id, str):
            add("invalid_entity_mapping_entry", "Entity mapping keys and values must be strings.", str(source_id))
        elif target_id not in graph.entities:
            add("mapping_target_missing", "Entity mapping target is absent from the materialized graph.", source_id)

    approved = audit.get("approved_groups", [])
    rejected = audit.get("rejected_group_ids", [])
    if not isinstance(approved, list) or not isinstance(rejected, list):
        add("invalid_group_audit", "Approved groups and rejected group IDs must be arrays.")
        approved, rejected = [], []
    approved_ids: set[str] = set()
    for group in approved:
        if not isinstance(group, Mapping):
            add("invalid_approved_group", "Approved group audit entries must be objects.")
            continue
        group_id = group.get("group_id")
        members = group.get("member_entity_ids")
        canonical = group.get("canonical_entity_id")
        if not isinstance(group_id, str) or group_id in approved_ids:
            add("duplicate_or_invalid_group_id", "Approved group IDs must be unique non-empty strings.", str(group_id))
        else:
            approved_ids.add(group_id)
        if not isinstance(members, list) or not members or canonical not in members:
            add("invalid_group_membership", "Approved group must list members and select its canonical ID from them.", str(group_id))
            continue
        for member_id in members:
            if mapping.get(member_id) != canonical:
                add("group_mapping_mismatch", "Approved member does not map to the group's canonical entity.", str(member_id))
        if canonical not in graph.entities:
            add("canonical_entity_missing", "Approved canonical entity is absent from the materialized graph.", str(canonical))
    rejected_set = set(item for item in rejected if isinstance(item, str))
    overlap = approved_ids & rejected_set
    for group_id in sorted(overlap):
        add("group_both_approved_and_rejected", "A group cannot be both approved and rejected.", group_id)

    source_entity_count = audit.get("source_entity_count")
    if isinstance(source_entity_count, int) and source_entity_count != len(mapping):
        add("source_entity_count_mismatch", "Source entity count does not match the entity mapping size.")
    materialized_entity_count = audit.get("materialized_entity_count")
    if isinstance(materialized_entity_count, int) and materialized_entity_count != len(graph.entities):
        add("materialized_entity_count_mismatch", "Audit materialized entity count does not match graph.")
    source_relation_count = audit.get("source_relation_count")
    materialized_relation_count = audit.get("materialized_relation_count")
    if isinstance(materialized_relation_count, int) and materialized_relation_count != len(graph.relations):
        add("materialized_relation_count_mismatch", "Audit materialized relation count does not match graph.")

    remapped = audit.get("remapped_relations", [])
    suppressed = audit.get("suppressed_self_relations", [])
    if not isinstance(remapped, list) or not isinstance(suppressed, list):
        add("invalid_relation_audit", "Remapped and suppressed relation audit entries must be arrays.")
        remapped, suppressed = [], []
    remapped_sources: set[str] = set()
    for item in remapped:
        if not isinstance(item, Mapping):
            add("invalid_remapped_relation", "Remapped relation entries must be objects.")
            continue
        source_relation_id = item.get("source_relation_id")
        materialized_id = item.get("materialized_relation_id")
        if not isinstance(source_relation_id, str) or source_relation_id in remapped_sources:
            add("duplicate_remapped_source_relation", "Remapped source relation IDs must be unique.", str(source_relation_id))
        else:
            remapped_sources.add(source_relation_id)
        relation = graph.relations.get(materialized_id) if isinstance(materialized_id, str) else None
        if relation is None:
            add("remapped_relation_missing", "Remapped relation is absent from the materialized graph.", str(materialized_id))
            continue
        if relation.qualifiers.get("source_relation_id") != source_relation_id:
            add("remapped_relation_source_id_mismatch", "Materialized relation does not retain its source relation ID.", relation.relation_id)
        if relation.source_id != item.get("source_id") or relation.target_id != item.get("target_id"):
            add("remapped_relation_endpoint_mismatch", "Remapped relation endpoints differ from the audit manifest.", relation.relation_id)

    suppressed_ids: set[str] = set()
    for item in suppressed:
        if not isinstance(item, Mapping):
            add("invalid_suppressed_relation", "Suppressed relation entries must be objects.")
            continue
        source_relation_id = item.get("source_relation_id")
        if not isinstance(source_relation_id, str) or source_relation_id in suppressed_ids:
            add("duplicate_suppressed_relation", "Suppressed source relation IDs must be unique.", str(source_relation_id))
        else:
            suppressed_ids.add(source_relation_id)
        if item.get("original_source_id") == item.get("original_target_id"):
            add("invalid_suppressed_relation_endpoints", "Suppressed source relation must record distinct original endpoints.", str(source_relation_id))
        evidence = item.get("evidence")
        if not isinstance(evidence, list) or not evidence:
            add("suppressed_relation_evidence_missing", "Suppressed relation audit must retain evidence.", str(source_relation_id))
        else:
            for evidence_item in evidence:
                if not isinstance(evidence_item, Mapping) or not evidence_item.get("source_database") or not evidence_item.get("source_record_id") or not any(evidence_item.get(name) for name in ("source_url", "pmid", "doi")):
                    add("suppressed_relation_evidence_invalid", "Suppressed relation evidence is not traceable.", str(source_relation_id))
                    break
    if remapped_sources & suppressed_ids:
        add("relation_audit_overlap", "A source relation cannot be both remapped and suppressed.")
    if isinstance(source_relation_count, int) and isinstance(materialized_relation_count, int):
        if source_relation_count != materialized_relation_count + len(suppressed):
            add("source_relation_count_mismatch", "Source relations must equal materialized relations plus suppressed self-relations.")
