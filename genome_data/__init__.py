"""Unified, backward-compatible data contracts for GenomeAI."""

from .schema import BioTextRecord, CoordinateRange, EntityReference, Modality, Provenance, ReferenceGenome, SequenceMetadata, SequenceRecord
from .alignment_dataset import AlignmentDatasetIndex, AlignmentPairDataset, ModalityPairBatchSampler, alignment_pair_collate, create_alignment_dataloader

__all__ = ["BioTextRecord", "CoordinateRange", "EntityReference", "Modality", "Provenance", "ReferenceGenome", "SequenceMetadata", "SequenceRecord", "AlignmentDatasetIndex", "AlignmentPairDataset", "ModalityPairBatchSampler", "alignment_pair_collate", "create_alignment_dataloader"]
