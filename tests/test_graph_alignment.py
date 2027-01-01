from __future__ import annotations

import unittest

from genome_data.schema import Modality
from genome_knowledge import (
    BioEntity, BioEntityType, BioKnowledgeGraph, BioRelation, BioRelationType,
    EvidenceReference, ExternalIdentifier,
)
from genome_knowledge.alignment import (
    ModalityEntityBinding, build_graph_alignment_pairs,
)


class GraphAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.graph = BioKnowledgeGraph([
            BioEntity("gene:7157", BioEntityType.GENE,
                      (ExternalIdentifier("NCBI Gene", "7157"),), preferred_name="TP53"),
            BioEntity("transcript:ENST1", BioEntityType.TRANSCRIPT,
                      (ExternalIdentifier("Ensembl", "ENST1"),)),
            BioEntity("protein:P04637", BioEntityType.PROTEIN,
                      (ExternalIdentifier("UniProt", "P04637"),)),
        ])
        evidence = EvidenceReference(
            source_database="Ensembl", source_record_id="ENST1",
            source_url="https://www.ensembl.org/id/ENST1",
            release="test", retrieved_at="2027-01-01T00:00:00Z",
        )
        self.graph.add_relation(BioRelation(
            "gene-transcript", BioRelationType.GENE_TRANSCRIPT,
            "gene:7157", "transcript:ENST1", (evidence,),
            qualifiers={"source": "fixture"},
        ))
        self.graph.add_relation(BioRelation(
            "transcript-protein", BioRelationType.TRANSCRIPT_PROTEIN,
            "transcript:ENST1", "protein:P04637", (evidence,),
        ))
        self.evidence = evidence

    def test_builds_directed_cross_modal_pairs_from_explicit_bindings(self):
        bindings = [
            ModalityEntityBinding("dna-1", Modality.DNA, "gene:7157", "train"),
            ModalityEntityBinding("rna-1", "rna", "transcript:ENST1", "train"),
            ModalityEntityBinding("protein-1", "protein", "protein:P04637", "train"),
        ]
        pairs = build_graph_alignment_pairs(self.graph, bindings)
        self.assertEqual(
            [(p.source_record_id, p.target_record_id, p.relation_type) for p in pairs],
            [
                ("dna-1", "rna-1", "gene_transcript"),
                ("rna-1", "protein-1", "transcript_protein"),
            ],
        )
        self.assertEqual(pairs[0].split, "train")

    def test_preserves_evidence_and_relation_qualifiers(self):
        pairs = build_graph_alignment_pairs(self.graph, [
            ModalityEntityBinding("dna-1", "dna", "gene:7157"),
            ModalityEntityBinding("rna-1", "rna", "transcript:ENST1"),
        ])
        payload = pairs[0].to_dict()
        self.assertEqual(payload["evidence"][0]["source_record_id"], "ENST1")
        self.assertEqual(payload["evidence"][0]["source_url"], self.evidence.source_url)
        self.assertEqual(payload["qualifiers"], {"source": "fixture"})

    def test_excludes_same_modality_pairs_by_default(self):
        pairs = build_graph_alignment_pairs(self.graph, [
            ModalityEntityBinding("gene-a", "dna", "gene:7157"),
            ModalityEntityBinding("gene-b", "dna", "gene:7157"),
            ModalityEntityBinding("tx", "rna", "transcript:ENST1"),
        ])
        self.assertEqual(len(pairs), 2)
        self.assertTrue(all(p.source_modality != p.target_modality for p in pairs))

    def test_can_include_same_modality_pairs_explicitly(self):
        pairs = build_graph_alignment_pairs(self.graph, [
            ModalityEntityBinding("gene-a", "dna", "gene:7157"),
            ModalityEntityBinding("gene-b", "dna", "gene:7157"),
        ], include_same_modality=True)
        self.assertEqual(len(pairs), 0)  # No relation has two bound endpoints.

    def test_excludes_pairs_crossing_known_splits(self):
        pairs = build_graph_alignment_pairs(self.graph, [
            ModalityEntityBinding("dna-train", "dna", "gene:7157", "train"),
            ModalityEntityBinding("rna-val", "rna", "transcript:ENST1", "validation"),
        ])
        self.assertEqual(pairs, ())

    def test_unknown_split_is_retained_as_unassigned(self):
        pairs = build_graph_alignment_pairs(self.graph, [
            ModalityEntityBinding("dna-train", "dna", "gene:7157", "train"),
            ModalityEntityBinding("rna-unknown", "rna", "transcript:ENST1"),
        ])
        self.assertEqual(len(pairs), 1)
        self.assertIsNone(pairs[0].split)

    def test_filters_modalities(self):
        pairs = build_graph_alignment_pairs(self.graph, [
            ModalityEntityBinding("dna", "dna", "gene:7157"),
            ModalityEntityBinding("rna", "rna", "transcript:ENST1"),
        ], modalities=("dna",))
        self.assertEqual(pairs, ())

    def test_rejects_unknown_graph_entity_binding(self):
        with self.assertRaisesRegex(ValueError, "unknown graph entity"):
            build_graph_alignment_pairs(self.graph, [
                ModalityEntityBinding("orphan", "dna", "gene:missing"),
            ])

    def test_rejects_invalid_binding_type(self):
        with self.assertRaises(TypeError):
            build_graph_alignment_pairs(self.graph, [object()])

    def test_rejects_empty_modality_filter(self):
        with self.assertRaises(ValueError):
            build_graph_alignment_pairs(self.graph, [], modalities=())

    def test_rejects_invalid_graph_and_flag(self):
        with self.assertRaises(TypeError):
            build_graph_alignment_pairs(object(), [])
        with self.assertRaises(TypeError):
            build_graph_alignment_pairs(self.graph, [], include_same_modality=1)

    def test_duplicate_bindings_are_idempotent_and_output_is_deterministic(self):
        binding = ModalityEntityBinding("dna", "dna", "gene:7157", "train")
        other = ModalityEntityBinding("rna", "rna", "transcript:ENST1", "train")
        first = build_graph_alignment_pairs(self.graph, [binding, other, binding])
        second = build_graph_alignment_pairs(self.graph, [other, binding])
        self.assertEqual(first, second)
        self.assertEqual(len(first), 1)


if __name__ == "__main__":
    unittest.main()
