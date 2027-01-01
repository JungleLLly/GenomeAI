from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator, Mapping

from .schema import (
    CoordinateRange, EntityReference, Modality, Provenance,
    ReferenceGenome, SequenceMetadata, SequenceRecord,
)


def _first(record: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        value = record.get(key)
        if value is not None and value != "":
            return value
    return None


class LegacyJSONLSequenceSource:
    """Read existing DNA/RNA/Protein JSONL without modifying source files."""

    def __init__(self, path: str | Path, modality: str | Modality, source_name: str | None = None):
        self.path = Path(path)
        self.modality = Modality(modality)
        if self.modality == Modality.TEXT:
            raise ValueError("Text JSONL is not a sequence source.")
        self.source_name = source_name

    def __iter__(self) -> Iterator[SequenceRecord]:
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    yield self._convert(json.loads(line))
                except Exception as exc:
                    raise ValueError(
                        f"Invalid {self.modality.value} record at {self.path}:{line_number}: {exc}"
                    ) from exc

    def _convert(self, raw: Mapping[str, Any]) -> SequenceRecord:
        sequence = raw.get("sequence")
        if not isinstance(sequence, str) or not sequence:
            raise ValueError("sequence must be a non-empty string.")

        if self.modality == Modality.DNA:
            entity_type = "chromosome"
            entity_id = str(_first(raw, "chromosome", "record_id") or "unknown")
        elif self.modality == Modality.RNA:
            entity_type = "transcript"
            entity_id = str(_first(raw, "transcript_id", "record_id") or "unknown")
        else:
            entity_type = "protein"
            entity_id = str(_first(raw, "protein_id", "record_id") or "unknown")

        gene_id = _first(raw, "gene_id")
        gene_name = _first(raw, "gene_name")
        transcript_id = _first(raw, "transcript_id")
        protein_id = _first(raw, "protein_id")
        record_id = str(
            _first(raw, "record_id", "chunk_id")
            or f"{self.modality.value}:{entity_id}:{raw.get('start', 0)}:{raw.get('end', len(sequence))}"
        )

        start, end = raw.get("start"), raw.get("end")
        coordinates = None
        if isinstance(start, int) and isinstance(end, int):
            coordinates = CoordinateRange(
                start=start, end=end, coordinate_system="0-based-half-open",
                sequence_name=str(_first(raw, "chromosome", "transcript_id", "protein_id") or entity_id),
            )

        digest = hashlib.sha256(sequence.encode("utf-8")).hexdigest()
        supplied_hash = _first(raw, "sha256")
        metadata = SequenceMetadata(
            length=len(sequence),
            sha256=str(supplied_hash or digest),
            valid_fraction=_first(raw, "valid_fraction"),
            gc_fraction=_first(raw, "gc_fraction"),
            n_fraction=_first(raw, "n_fraction"),
            statistics_scope=str(raw.get("statistics_scope", "legacy-unspecified")),
        )

        known = {
            "record_id", "chunk_id", "chromosome", "transcript_id", "protein_id",
            "gene_id", "gene_name", "start", "end", "length", "sequence", "split",
            "sha256", "valid_fraction", "gc_fraction", "n_fraction",
            "statistics_scope", "header", "protein_name", "transcript_name",
        }
        attributes = {key: value for key, value in raw.items() if key not in known}
        for key in ("header", "protein_name", "transcript_name"):
            if key in raw:
                attributes[key] = raw[key]

        return SequenceRecord(
            record_id=record_id,
            modality=self.modality,
            entity=EntityReference(
                entity_type=entity_type, entity_id=entity_id,
                gene_id=str(gene_id) if gene_id is not None else None,
                gene_name=str(gene_name) if gene_name is not None else None,
                transcript_id=str(transcript_id) if transcript_id is not None else None,
                protein_id=str(protein_id) if protein_id is not None else None,
            ),
            sequence=sequence,
            sequence_metadata=metadata,
            split=raw.get("split"),
            reference=ReferenceGenome(
                assembly=_first(raw, "assembly", "assembly_name"),
                accession=_first(raw, "accession", "assembly_accession"),
                source_database=self.source_name,
            ),
            coordinates=coordinates,
            provenance=Provenance(
                source=self.source_name or _first(raw, "source", "database"),
                source_accession=_first(raw, "accession", "source_accession"),
                source_file=str(self.path),
            ),
            attributes=attributes,
        )
