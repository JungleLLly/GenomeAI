from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from typing import Any, Iterable, Mapping


class BioEntityType(str, Enum):
    GENE = "gene"
    TRANSCRIPT = "transcript"
    PROTEIN = "protein"
    DISEASE = "disease"
    PATHWAY = "pathway"


class BioRelationType(str, Enum):
    GENE_TRANSCRIPT = "gene_transcript"
    TRANSCRIPT_PROTEIN = "transcript_protein"
    PROTEIN_DISEASE = "protein_disease"
    GENE_PATHWAY = "gene_pathway"
    PROTEIN_PATHWAY = "protein_pathway"


_RELATION_ENDPOINTS: dict[BioRelationType, tuple[BioEntityType, BioEntityType]] = {
    BioRelationType.GENE_TRANSCRIPT: (BioEntityType.GENE, BioEntityType.TRANSCRIPT),
    BioRelationType.TRANSCRIPT_PROTEIN: (BioEntityType.TRANSCRIPT, BioEntityType.PROTEIN),
    BioRelationType.PROTEIN_DISEASE: (BioEntityType.PROTEIN, BioEntityType.DISEASE),
    BioRelationType.GENE_PATHWAY: (BioEntityType.GENE, BioEntityType.PATHWAY),
    BioRelationType.PROTEIN_PATHWAY: (BioEntityType.PROTEIN, BioEntityType.PATHWAY),
}


@dataclass(frozen=True)
class ExternalIdentifier:
    """A namespace-qualified identifier; values are never inferred or remapped."""
    namespace: str
    value: str

    def __post_init__(self) -> None:
        if not self.namespace.strip() or not self.value.strip():
            raise ValueError("Identifier namespace and value must be non-empty.")


@dataclass(frozen=True)
class EvidenceReference:
    """Traceable source supporting one asserted graph edge."""
    source_database: str
    source_record_id: str
    source_url: str | None = None
    pmid: str | None = None
    doi: str | None = None
    release: str | None = None
    retrieved_at: str | None = None
    evidence_code: str | None = None
    assertion: str | None = None

    def __post_init__(self) -> None:
        if not self.source_database.strip() or not self.source_record_id.strip():
            raise ValueError("Evidence requires source_database and source_record_id.")
        if not any((self.source_url, self.pmid, self.doi)):
            raise ValueError("Evidence requires at least one traceable locator: source_url, PMID, or DOI.")


@dataclass(frozen=True)
class BioEntity:
    entity_id: str
    entity_type: BioEntityType
    identifiers: tuple[ExternalIdentifier, ...]
    preferred_name: str | None = None
    synonyms: tuple[str, ...] = ()
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "entity_type", BioEntityType(self.entity_type))
        if not self.entity_id.strip():
            raise ValueError("entity_id must be non-empty.")
        if not self.identifiers:
            raise ValueError("Every biological entity requires at least one external identifier.")
        if len(set(self.identifiers)) != len(self.identifiers):
            raise ValueError("Entity identifiers must be unique.")


@dataclass(frozen=True)
class BioRelation:
    relation_id: str
    relation_type: BioRelationType
    source_id: str
    target_id: str
    evidence: tuple[EvidenceReference, ...]
    qualifiers: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "relation_type", BioRelationType(self.relation_type))
        if not self.relation_id.strip() or not self.source_id.strip() or not self.target_id.strip():
            raise ValueError("Relation ID and endpoint IDs must be non-empty.")
        if self.source_id == self.target_id:
            raise ValueError("Self-relations are not supported.")
        if not self.evidence:
            raise ValueError("Every biological relation must include at least one evidence reference.")


class BioKnowledgeGraph:
    """Small, deterministic, evidence-first graph container (no DB dependency)."""

    def __init__(
        self,
        entities: Iterable[BioEntity] = (),
        relations: Iterable[BioRelation] = (),
    ) -> None:
        self.entities: dict[str, BioEntity] = {}
        self.relations: dict[str, BioRelation] = {}
        for entity in entities:
            self.add_entity(entity)
        for relation in relations:
            self.add_relation(relation)

    def add_entity(self, entity: BioEntity) -> None:
        if entity.entity_id in self.entities:
            if self.entities[entity.entity_id] != entity:
                raise ValueError(f"Conflicting entity ID: {entity.entity_id}")
            return
        self.entities[entity.entity_id] = entity

    def add_relation(self, relation: BioRelation) -> None:
        if relation.relation_id in self.relations:
            if self.relations[relation.relation_id] != relation:
                raise ValueError(f"Conflicting relation ID: {relation.relation_id}")
            return
        if relation.source_id not in self.entities or relation.target_id not in self.entities:
            raise ValueError("Relation endpoints must be added before the relation.")
        expected_source, expected_target = _RELATION_ENDPOINTS[relation.relation_type]
        source = self.entities[relation.source_id]
        target = self.entities[relation.target_id]
        if source.entity_type != expected_source or target.entity_type != expected_target:
            raise ValueError(
                f"{relation.relation_type.value} requires "
                f"{expected_source.value} -> {expected_target.value} endpoints."
            )
        self.relations[relation.relation_id] = relation

    def get_entity(self, entity_id: str) -> BioEntity:
        return self.entities[entity_id]

    def relations_for(self, entity_id: str) -> tuple[BioRelation, ...]:
        if entity_id not in self.entities:
            raise KeyError(entity_id)
        return tuple(
            relation for relation in self.relations.values()
            if relation.source_id == entity_id or relation.target_id == entity_id
        )

    def neighbors(self, entity_id: str) -> tuple[BioEntity, ...]:
        adjacent = {
            relation.target_id if relation.source_id == entity_id else relation.source_id
            for relation in self.relations_for(entity_id)
        }
        return tuple(self.entities[key] for key in sorted(adjacent))

    def to_dict(self) -> dict[str, Any]:
        entities = []
        for entity in sorted(self.entities.values(), key=lambda item: item.entity_id):
            entities.append({
                "entity_id": entity.entity_id,
                "entity_type": entity.entity_type.value,
                "identifiers": [asdict(item) for item in sorted(entity.identifiers, key=lambda x: (x.namespace, x.value))],
                "preferred_name": entity.preferred_name,
                "synonyms": list(entity.synonyms),
                "attributes": dict(entity.attributes),
            })
        relations = []
        for relation in sorted(self.relations.values(), key=lambda item: item.relation_id):
            relations.append({
                "relation_id": relation.relation_id,
                "relation_type": relation.relation_type.value,
                "source_id": relation.source_id,
                "target_id": relation.target_id,
                "evidence": [asdict(item) for item in relation.evidence],
                "qualifiers": dict(relation.qualifiers),
            })
        return {"schema_version": "1.0", "entities": entities, "relations": relations}

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "BioKnowledgeGraph":
        version = payload.get("schema_version", "1.0")
        if version != "1.0":
            raise ValueError(f"Unsupported knowledge graph schema version: {version}")
        entities = [
            BioEntity(
                entity_id=item["entity_id"],
                entity_type=BioEntityType(item["entity_type"]),
                identifiers=tuple(ExternalIdentifier(**identifier) for identifier in item["identifiers"]),
                preferred_name=item.get("preferred_name"),
                synonyms=tuple(item.get("synonyms", ())),
                attributes=item.get("attributes", {}),
            )
            for item in payload.get("entities", ())
        ]
        relations = [
            BioRelation(
                relation_id=item["relation_id"],
                relation_type=BioRelationType(item["relation_type"]),
                source_id=item["source_id"],
                target_id=item["target_id"],
                evidence=tuple(EvidenceReference(**evidence) for evidence in item["evidence"]),
                qualifiers=item.get("qualifiers", {}),
            )
            for item in payload.get("relations", ())
        ]
        return cls(entities=entities, relations=relations)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def from_json(cls, value: str) -> "BioKnowledgeGraph":
        payload = json.loads(value)
        if not isinstance(payload, dict):
            raise ValueError("Knowledge graph JSON root must be an object.")
        return cls.from_dict(payload)
