from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from genome_data.schema import Modality

from .graph import BioKnowledgeGraph, BioRelation, EvidenceReference


@dataclass(frozen=True)
class ModalityEntityBinding:
    """An explicit link from one modality record to a graph entity.

    Bindings are supplied by an upstream, audited identifier-mapping step.
    This module never guesses identity from names, sequence content, or text.
    """

    record_id: str
    modality: Modality | str
    entity_id: str
    split: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "modality", Modality(self.modality))
        if not isinstance(self.record_id, str) or not self.record_id.strip():
            raise ValueError("record_id must be a non-empty string.")
        if not isinstance(self.entity_id, str) or not self.entity_id.strip():
            raise ValueError("entity_id must be a non-empty string.")
        if self.split is not None and (
            not isinstance(self.split, str) or not self.split.strip()
        ):
            raise ValueError("split must be a non-empty string when provided.")


@dataclass(frozen=True)
class GraphAlignmentPair:
    """A directed, evidence-backed cross-modal positive pair."""

    source_record_id: str
    source_modality: Modality
    source_entity_id: str
    target_record_id: str
    target_modality: Modality
    target_entity_id: str
    relation_id: str
    relation_type: str
    evidence: tuple[EvidenceReference, ...]
    qualifiers: Mapping[str, Any] = field(default_factory=dict)
    split: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_record_id": self.source_record_id,
            "source_modality": self.source_modality.value,
            "source_entity_id": self.source_entity_id,
            "target_record_id": self.target_record_id,
            "target_modality": self.target_modality.value,
            "target_entity_id": self.target_entity_id,
            "relation_id": self.relation_id,
            "relation_type": self.relation_type,
            "evidence": [asdict(item) for item in self.evidence],
            "qualifiers": dict(self.qualifiers),
            "split": self.split,
        }


def build_graph_alignment_pairs(
    graph: BioKnowledgeGraph,
    bindings: Iterable[ModalityEntityBinding],
    *,
    modalities: Sequence[Modality | str] | None = None,
    include_same_modality: bool = False,
) -> tuple[GraphAlignmentPair, ...]:
    """Build deterministic positive pairs from explicit record/entity bindings.

    For each evidence-backed graph relation, records bound to its source entity
    are paired with records bound to its target entity. Relation direction and
    evidence are preserved. By default, same-modality pairs are excluded.

    If both bindings declare different data splits, that pair is excluded to
    prevent cross-split supervision leakage. If either split is unknown, the
    resulting pair has split=None and must be assigned/audited downstream.
    """
    if not isinstance(graph, BioKnowledgeGraph):
        raise TypeError("graph must be a BioKnowledgeGraph.")
    if not isinstance(include_same_modality, bool):
        raise TypeError("include_same_modality must be a bool.")

    allowed = set(Modality(item) for item in modalities) if modalities is not None else set(Modality)
    if not allowed:
        raise ValueError("modalities must include at least one modality.")

    by_entity: dict[str, set[ModalityEntityBinding]] = {}
    seen_bindings: set[ModalityEntityBinding] = set()
    for binding in bindings:
        if not isinstance(binding, ModalityEntityBinding):
            raise TypeError("bindings must contain ModalityEntityBinding values.")
        if binding.entity_id not in graph.entities:
            raise ValueError(
                f"Binding '{binding.record_id}' references unknown graph entity "
                f"'{binding.entity_id}'."
            )
        if binding in seen_bindings:
            continue
        seen_bindings.add(binding)
        if binding.modality in allowed:
            by_entity.setdefault(binding.entity_id, set()).add(binding)

    pairs: list[GraphAlignmentPair] = []
    for relation in sorted(graph.relations.values(), key=lambda item: item.relation_id):
        source_bindings = sorted(
            by_entity.get(relation.source_id, ()),
            key=lambda item: (item.modality.value, item.record_id, item.split or ""),
        )
        target_bindings = sorted(
            by_entity.get(relation.target_id, ()),
            key=lambda item: (item.modality.value, item.record_id, item.split or ""),
        )
        for source in source_bindings:
            for target in target_bindings:
                if not include_same_modality and source.modality == target.modality:
                    continue
                if source.split is not None and target.split is not None and source.split != target.split:
                    continue
                split = source.split if source.split == target.split else None
                pairs.append(GraphAlignmentPair(
                    source_record_id=source.record_id,
                    source_modality=source.modality,
                    source_entity_id=source.entity_id,
                    target_record_id=target.record_id,
                    target_modality=target.modality,
                    target_entity_id=target.entity_id,
                    relation_id=relation.relation_id,
                    relation_type=relation.relation_type.value,
                    evidence=relation.evidence,
                    qualifiers=dict(relation.qualifiers),
                    split=split,
                ))

    pairs.sort(key=lambda item: (
        item.relation_id,
        item.source_modality.value,
        item.source_record_id,
        item.target_modality.value,
        item.target_record_id,
    ))
    return tuple(pairs)
