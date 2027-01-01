from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import Dataset

from genome_data.adapters import LegacyJSONLSequenceSource
from genome_data.interfaces import SequenceDatasetAdapter
from genome_data.schema import (
    CoordinateRange, EntityReference, Modality, SequenceMetadata, SequenceRecord,
)


class _LegacyDataset(Dataset):
    def __len__(self):
        return 1

    def __getitem__(self, index):
        return {
            "input_ids": torch.tensor([1, 2]),
            "labels": torch.tensor([-100, 2]),
            "attention_mask": torch.tensor([1, 1]),
        }


class UnifiedDataInterfaceTests(unittest.TestCase):
    def test_sequence_record_round_trip(self):
        record = SequenceRecord(
            record_id="dna:chr22:0:4", modality=Modality.DNA,
            entity=EntityReference("chromosome", "chr22"), sequence="ACGT",
            sequence_metadata=SequenceMetadata(length=4),
            coordinates=CoordinateRange(0, 4),
        )
        restored = SequenceRecord.from_dict(record.to_dict())
        self.assertEqual(restored, record)
        self.assertEqual(restored.content_sha256(), record.content_sha256())

    def test_rejects_sequence_length_mismatch(self):
        with self.assertRaisesRegex(ValueError, "must equal"):
            SequenceRecord(
                record_id="rna:tx1:0:4", modality=Modality.RNA,
                entity=EntityReference("transcript", "tx1"), sequence="ACGU",
                sequence_metadata=SequenceMetadata(length=3),
            )

    def test_rejects_invalid_coordinate_span(self):
        with self.assertRaisesRegex(ValueError, "Coordinate span"):
            SequenceRecord(
                record_id="dna:chr1:0:5", modality=Modality.DNA,
                entity=EntityReference("chromosome", "chr1"), sequence="ACGT",
                sequence_metadata=SequenceMetadata(length=4),
                coordinates=CoordinateRange(0, 5),
            )

    def test_legacy_dna_jsonl_is_normalized(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "train.jsonl"
            path.write_text(json.dumps({
                "chromosome": "chr22", "start": 100, "end": 104,
                "sequence": "ACGT", "split": "train",
            }) + "\n", encoding="utf-8")
            records = list(LegacyJSONLSequenceSource(path, "dna", "NCBI"))
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].modality, Modality.DNA)
        self.assertEqual(records[0].entity.entity_id, "chr22")
        self.assertEqual(records[0].coordinates.start, 100)
        self.assertEqual(records[0].sequence_metadata.length, 4)

    def test_legacy_rna_and_protein_ids(self):
        fixtures = [
            ("rna", {"transcript_id": "NM_1.1", "gene_id": "G1", "sequence": "ACGU"}),
            ("protein", {"protein_id": "NP_1.1", "gene_name": "TP53", "sequence": "MPEP"}),
        ]
        with tempfile.TemporaryDirectory() as temp:
            for modality, row in fixtures:
                path = Path(temp) / f"{modality}.jsonl"
                path.write_text(json.dumps(row) + "\n", encoding="utf-8")
                record = next(iter(LegacyJSONLSequenceSource(path, modality)))
                self.assertEqual(record.modality.value, modality)
                self.assertEqual(record.sequence, row["sequence"])

    def test_adapter_preserves_legacy_model_batch_contract(self):
        wrapped = SequenceDatasetAdapter(_LegacyDataset(), "dna")
        item = wrapped[0]
        self.assertEqual(wrapped.modality, "dna")
        self.assertEqual(set(item), {"input_ids", "labels", "attention_mask"})


if __name__ == "__main__":
    unittest.main()
