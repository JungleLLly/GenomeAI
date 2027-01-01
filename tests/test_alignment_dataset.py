from __future__ import annotations

import json
import unittest

from genome_data.schema import Modality
from genome_knowledge import (
    AlignmentDataset, BioEntity, BioEntityType, BioKnowledgeGraph, BioRelation,
    BioRelationType, EvidenceReference, ExternalIdentifier, ModalityEntityBinding,
    build_alignment_dataset, build_graph_alignment_pairs,
)


class AlignmentDatasetTests(unittest.TestCase):
    def setUp(self):
        self.graph = BioKnowledgeGraph([
            BioEntity("gene:1", BioEntityType.GENE, (ExternalIdentifier("NCBI Gene", "1"),)),
            BioEntity("transcript:1", BioEntityType.TRANSCRIPT, (ExternalIdentifier("Ensembl", "ENST1"),)),
            BioEntity("protein:1", BioEntityType.PROTEIN, (ExternalIdentifier("UniProt", "P1"),)),
        ])
        evidence = EvidenceReference(
            source_database="Ensembl", source_record_id="ENST1",
            source_url="https://example.org/ENST1",
        )
        self.graph.add_relation(BioRelation(
            "r1", BioRelationType.GENE_TRANSCRIPT, "gene:1", "transcript:1", (evidence,)
        ))
        self.graph.add_relation(BioRelation(
            "r2", BioRelationType.TRANSCRIPT_PROTEIN, "transcript:1", "protein:1", (evidence,)
        ))
        self.pairs = build_graph_alignment_pairs(self.graph, [
            ModalityEntityBinding("dna-1", Modality.DNA, "gene:1", "train"),
            ModalityEntityBinding("rna-1", Modality.RNA, "transcript:1", "train"),
            ModalityEntityBinding("protein-1", Modality.PROTEIN, "protein:1", "validation"),
        ])

    def test_builds_examples_and_split_counts(self):
        dataset = build_alignment_dataset(self.pairs[:1])
        self.assertIsInstance(dataset, AlignmentDataset)
        self.assertEqual(dataset.split_counts, {"train": 1, "validation": 0, "test": 0})
        self.assertEqual(dataset.examples[0].split, "train")

    def test_preserves_relation_and_evidence_payload(self):
        item = build_alignment_dataset(self.pairs[:1]).examples[0].to_dict()
        self.assertEqual(item["pair"]["relation_id"], "r1")
        self.assertEqual(item["pair"]["evidence"][0]["source_record_id"], "ENST1")

    def test_requires_explicit_split_for_unassigned_pair(self):
        pair = build_graph_alignment_pairs(self.graph, [
            ModalityEntityBinding("dna", "dna", "gene:1"),
            ModalityEntityBinding("rna", "rna", "transcript:1"),
        ])[0]
        with self.assertRaisesRegex(ValueError, "no auditable split"):
            build_alignment_dataset([pair])

    def test_resolves_split_from_record_assignments(self):
        pair = build_graph_alignment_pairs(self.graph, [
            ModalityEntityBinding("dna", "dna", "gene:1"),
            ModalityEntityBinding("rna", "rna", "transcript:1"),
        ])[0]
        dataset = build_alignment_dataset(
            [pair], record_splits={"dna": "train", "rna": "train"}
        )
        self.assertEqual(dataset.examples[0].split, "train")

    def test_rejects_cross_split_pair(self):
        pair = build_graph_alignment_pairs(self.graph, [
            ModalityEntityBinding("dna", "dna", "gene:1"),
            ModalityEntityBinding("rna", "rna", "transcript:1"),
        ])[0]
        with self.assertRaisesRegex(ValueError, "crosses dataset splits"):
            build_alignment_dataset(
                [pair], record_splits={"dna": "train", "rna": "validation"}
            )

    def test_rejects_conflict_with_pair_split(self):
        pair = self.pairs[0]
        with self.assertRaisesRegex(ValueError, "conflicts with record split"):
            build_alignment_dataset([pair], record_splits={"dna-1": "validation"})

    def test_rejects_record_reused_across_splits(self):
        pairs = build_graph_alignment_pairs(self.graph, [
            ModalityEntityBinding("dna-1", "dna", "gene:1", "train"),
            ModalityEntityBinding("rna-shared", "rna", "transcript:1", "train"),
            ModalityEntityBinding("rna-shared", "rna", "transcript:1", "validation"),
            ModalityEntityBinding("protein-1", "protein", "protein:1", "validation"),
        ])
        with self.assertRaisesRegex(ValueError, "appears in multiple splits"):
            build_alignment_dataset(pairs)

    def test_jsonl_is_valid_and_deterministic(self):
        first = build_alignment_dataset(self.pairs[:1])
        second = build_alignment_dataset(reversed(self.pairs[:1]))
        self.assertEqual(first.to_jsonl(), second.to_jsonl())
        payload = json.loads(first.to_jsonl().strip())
        self.assertEqual(payload["example_id"], first.examples[0].example_id)

    def test_duplicate_pairs_are_idempotent(self):
        dataset = build_alignment_dataset([self.pairs[0], self.pairs[0]])
        self.assertEqual(len(dataset.examples), 1)

    def test_rejects_invalid_inputs_and_splits(self):
        with self.assertRaises(TypeError):
            build_alignment_dataset([object()])
        with self.assertRaises(ValueError):
            build_alignment_dataset([], allowed_splits=())
        with self.assertRaises(ValueError):
            build_alignment_dataset([], allowed_splits=("train", "train"))
        with self.assertRaises(ValueError):
            build_alignment_dataset([], record_splits={"x": "holdout"})


if __name__ == "__main__":
    unittest.main()
