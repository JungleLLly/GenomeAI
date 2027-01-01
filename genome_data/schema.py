from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
import json
from typing import Any, Mapping


class Modality(str, Enum):
    DNA = "dna"
    RNA = "rna"
    PROTEIN = "protein"
    TEXT = "text"


@dataclass(frozen=True)
class EntityReference:
    entity_type: str
    entity_id: str
    gene_id: str | None = None
    gene_name: str | None = None
    transcript_id: str | None = None
    protein_id: str | None = None

    def __post_init__(self) -> None:
        if not self.entity_type.strip() or not self.entity_id.strip():
            raise ValueError("entity_type and entity_id must be non-empty.")


@dataclass(frozen=True)
class ReferenceGenome:
    assembly: str | None = None
    accession: str | None = None
    source_database: str | None = None


@dataclass(frozen=True)
class CoordinateRange:
    start: int
    end: int
    coordinate_system: str = "0-based-half-open"
    sequence_name: str | None = None

    def __post_init__(self) -> None:
        if self.start < 0 or self.end < self.start:
            raise ValueError("Coordinates must satisfy 0 <= start <= end.")
        if self.coordinate_system not in {
            "0-based-half-open", "1-based-closed", "not-applicable"
        }:
            raise ValueError(f"Unsupported coordinate_system: {self.coordinate_system}")


@dataclass(frozen=True)
class SequenceMetadata:
    length: int
    sha256: str | None = None
    valid_fraction: float | None = None
    gc_fraction: float | None = None
    n_fraction: float | None = None
    statistics_scope: str = "record"

    def __post_init__(self) -> None:
        if self.length < 0:
            raise ValueError("Sequence length cannot be negative.")
        for name in ("valid_fraction", "gc_fraction", "n_fraction"):
            value = getattr(self, name)
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1.")
        if self.sha256 is not None and (
            len(self.sha256) != 64
            or any(char not in "0123456789abcdefABCDEF" for char in self.sha256)
        ):
            raise ValueError("sha256 must be a 64-character hexadecimal digest.")


@dataclass(frozen=True)
class Provenance:
    source: str | None = None
    source_accession: str | None = None
    source_file: str | None = None
    source_url: str | None = None
    retrieved_at: str | None = None
    release: str | None = None
    license: str | None = None


@dataclass(frozen=True)
class SequenceRecord:
    record_id: str
    modality: Modality
    entity: EntityReference
    sequence: str
    sequence_metadata: SequenceMetadata
    split: str | None = None
    reference: ReferenceGenome = field(default_factory=ReferenceGenome)
    coordinates: CoordinateRange | None = None
    provenance: Provenance = field(default_factory=Provenance)
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "modality", Modality(self.modality))
        if not self.record_id.strip():
            raise ValueError("record_id must be non-empty.")
        if self.modality == Modality.TEXT:
            raise ValueError("Use BioTextRecord for text documents.")
        if not isinstance(self.sequence, str) or not self.sequence:
            raise ValueError("sequence must be a non-empty string.")
        if len(self.sequence) != self.sequence_metadata.length:
            raise ValueError("sequence_metadata.length must equal len(sequence).")
        if self.coordinates is not None:
            span = self.coordinates.end - self.coordinates.start
            if span != self.sequence_metadata.length:
                raise ValueError("Coordinate span must equal sequence length.")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SequenceRecord":
        return cls(
            record_id=str(data["record_id"]),
            modality=Modality(data["modality"]),
            entity=EntityReference(**data["entity"]),
            sequence=str(data["sequence"]),
            sequence_metadata=SequenceMetadata(**data["sequence_metadata"]),
            split=data.get("split"),
            reference=ReferenceGenome(**data.get("reference", {})),
            coordinates=CoordinateRange(**data["coordinates"]) if data.get("coordinates") is not None else None,
            provenance=Provenance(**data.get("provenance", {})),
            attributes=data.get("attributes", {}),
        )

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["modality"] = self.modality.value
        return result

    def content_sha256(self) -> str:
        return hashlib.sha256(self.sequence.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class BioTextRecord:
    record_id: str
    text: str
    title: str | None = None
    abstract: str | None = None
    source: str | None = None
    source_accession: str | None = None
    split: str | None = None
    attributes: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.record_id.strip():
            raise ValueError("record_id must be non-empty.")
        if not self.text.strip():
            raise ValueError("text must be non-empty.")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BioTextRecord":
        return cls(**data)


def canonical_json(record: SequenceRecord | BioTextRecord) -> str:
    """Serialize a record deterministically for manifests and fingerprints."""
    payload = record.to_dict() if isinstance(record, SequenceRecord) else asdict(record)
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
