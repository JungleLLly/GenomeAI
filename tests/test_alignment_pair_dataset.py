from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import torch

from genome_data.alignment_dataset import (
    AlignmentPairDataset, alignment_pair_collate, create_alignment_dataloader,
)
from genome_data.schema import (
    BioTextRecord, EntityReference, Modality, Provenance, SequenceMetadata,
    SequenceRecord,
)
from genome_models.dna.dataset import DNAKmerTokenizer
from genome_models.protein.dataset import AminoAcidTokenizer


class AlignmentPairDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.dna_path = self.root / "dna.jsonl"
        self.protein_path = self.root / "protein.jsonl"
        self.text_path = self.root / "text.jsonl"
        dna = SequenceRecord(
            record_id="dna-1", modality=Modality.DNA,
            entity=EntityReference("gene", "gene:1"),
            sequence="ACGTACGT",
            sequence_metadata=SequenceMetadata(length=8),
            split=None, provenance=Provenance(source="fixture"),
        )
        protein = SequenceRecord(
            record_id="protein-1", modality=Modality.PROTEIN,
            entity=EntityReference("protein", "protein:1"),
            sequence="ACDEFG",
            sequence_metadata=SequenceMetadata(length=6),
            split=None,
        )
        text = BioTextRecord(
            record_id="text-1", text="tumor suppressor gene",
            title="fixture", split="train",
        )
        self.dna_path.write_text(json.dumps(dna.to_dict()) + "\n", encoding="utf-8")
        self.protein_path.write_text(json.dumps(protein.to_dict()) + "\n", encoding="utf-8")
        self.text_path.write_text(json.dumps({
            "record_id": text.record_id, "text": text.text, "title": text.title,
            "abstract": text.abstract, "source": text.source,
            "source_accession": text.source_accession, "split": text.split,
            "attributes": dict(text.attributes),
        }) + "\n", encoding="utf-8")
        self.alignment_path = self.root / "alignment.jsonl"
        examples = [
            {
                "example_id": "ex-dna-protein", "split": "train",
                "pair": {
                    "source_record_id": "dna-1", "source_modality": "dna",
                    "target_record_id": "protein-1", "target_modality": "protein",
                    "relation_id": "r1", "relation_type": "gene_protein",
                    "evidence": [{"source_database": "fixture"}],
                    "qualifiers": {"reviewed": True},
                },
            },
            {
                "example_id": "ex-text-dna", "split": "train",
                "pair": {
                    "source_record_id": "text-1", "source_modality": "text",
                    "target_record_id": "dna-1", "target_modality": "dna",
                    "relation_id": "r2", "relation_type": "text_gene",
                    "evidence": [{"source_database": "fixture"}],
                    "qualifiers": {},
                },
            },
            {
                "example_id": "ex-validation", "split": "validation",
                "pair": {
                    "source_record_id": "dna-1", "source_modality": "dna",
                    "target_record_id": "protein-1", "target_modality": "protein",
                    "relation_id": "r3", "relation_type": "gene_protein",
                    "evidence": [], "qualifiers": {},
                },
            },
        ]
        self.alignment_path.write_text(
            "".join(json.dumps(item) + "\n" for item in examples), encoding="utf-8"
        )

    def tearDown(self):
        self.temp.cleanup()

    def make_dataset(self, split="train"):
        return AlignmentPairDataset(
            self.alignment_path,
            record_paths={
                "dna": self.dna_path, "protein": self.protein_path,
                "text": self.text_path,
            },
            tokenizers={
                "dna": DNAKmerTokenizer(k=2),
                "protein": AminoAcidTokenizer(),
                "text": lambda value: [len(token) for token in value.split()],
            },
            split=split,
            max_lengths={"dna": 8, "protein": 8, "text": 8},
        )

    def test_loads_and_tokenizes_multiple_modalities_lazily(self):
        dataset = self.make_dataset()
        self.assertEqual(len(dataset), 2)
        item = dataset[0]
        self.assertEqual(item["source_modality"], "dna")
        self.assertEqual(item["target_modality"], "protein")
        self.assertEqual(item["source_input_ids"].dtype, torch.long)
        self.assertEqual(item["target_input_ids"].numel(), 6)
        self.assertEqual(item["evidence"][0]["source_database"], "fixture")
        self.assertEqual(item["qualifiers"], {"reviewed": True})
        dataset.close()

    def test_text_records_are_supported(self):
        dataset = self.make_dataset()
        item = next(dataset[i] for i in range(len(dataset)) if dataset.samples[i]["source_modality"] == "text")
        self.assertEqual(item["source_input_ids"].tolist(), [5, 10, 4])
        dataset.close()

    def test_filters_by_split(self):
        dataset = self.make_dataset("validation")
        self.assertEqual(len(dataset), 1)
        self.assertEqual(dataset[0]["split"], "validation")
        dataset.close()

    def test_collate_groups_different_modality_pairs(self):
        dataset = self.make_dataset()
        batch = alignment_pair_collate([dataset[0], dataset[1]], pad_token_ids={"dna": 0, "protein": 0, "text": 0})
        self.assertEqual(set(batch["group_keys"]), {"dna_to_protein", "text_to_dna"})
        group = batch["groups"]["dna_to_protein"]
        self.assertEqual(group["source_input_ids"].shape[0], 1)
        self.assertTrue(group["source_attention_mask"].all())
        self.assertEqual(group["metadata"][0]["relation_id"], "r1")
        dataset.close()

    def test_dataloader_is_iterable(self):
        dataset = self.make_dataset()
        loader = create_alignment_dataloader(dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        self.assertEqual(len(batch["groups"]), 2)
        dataset.close()

    def test_rejects_missing_record(self):
        self.dna_path.write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "referenced by alignment examples are missing"):
            self.make_dataset()

    def test_rejects_missing_modality_configuration(self):
        with self.assertRaisesRegex(ValueError, "No tokenizer configured"):
            AlignmentPairDataset(
                self.alignment_path,
                record_paths={"dna": self.dna_path, "protein": self.protein_path, "text": self.text_path},
                tokenizers={"dna": DNAKmerTokenizer(k=2), "protein": AminoAcidTokenizer()},
            )

    def test_rejects_duplicate_alignment_example_id(self):
        line = json.loads(self.alignment_path.read_text(encoding="utf-8").splitlines()[0])
        with self.alignment_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")
        with self.assertRaisesRegex(ValueError, "Duplicate alignment example_id"):
            self.make_dataset()

    def test_rejects_empty_split(self):
        with self.assertRaisesRegex(ValueError, "No alignment examples"):
            self.make_dataset("test")

    def test_rejects_invalid_dna_symbols(self):
        row = json.loads(self.dna_path.read_text(encoding="utf-8"))
        row["sequence"] = "ACGT-ACGT"
        row["sequence_metadata"]["length"] = len(row["sequence"])
        self.dna_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        dataset = self.make_dataset()
        try:
            with self.assertRaisesRegex(ValueError, "invalid dna symbols"):
                dataset[0]
        finally:
            dataset.close()

    def test_rejects_protein_stop_symbol(self):
        row = json.loads(self.protein_path.read_text(encoding="utf-8"))
        row["sequence"] = "ACD*FG"
        self.protein_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        dataset = self.make_dataset()
        try:
            with self.assertRaisesRegex(ValueError, "invalid protein symbols"):
                dataset[0]
        finally:
            dataset.close()

    def test_rejects_empty_tokenizer_output(self):
        dataset = self.make_dataset()
        dataset.tokenizers["dna"] = lambda value: []
        with self.assertRaisesRegex(ValueError, "empty sequence"):
            dataset[0]
        dataset.close()


if __name__ == "__main__":
    unittest.main()
