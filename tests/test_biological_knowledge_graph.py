from __future__ import annotations

import unittest

from genome_knowledge import (
    BioEntity,
    BioEntityType,
    BioKnowledgeGraph,
    BioRelation,
    BioRelationType,
    EvidenceReference,
    ExternalIdentifier,
)


def entity(entity_id: str, kind: BioEntityType, namespace: str, value: str) -> BioEntity:
    return BioEntity(
        entity_id=entity_id,
        entity_type=kind,
        identifiers=(ExternalIdentifier(namespace, value),),
        preferred_name=entity_id,
    )


def evidence() -> EvidenceReference:
    return EvidenceReference(
        source_database="NCBI",
        source_record_id="gene2pubmed:123",
        pmid="12345678",
        release="2026",
        assertion="curated association",
    )


class BiologicalKnowledgeGraphTests(unittest.TestCase):
    def setUp(self):
        self.gene = entity("gene:1", BioEntityType.GENE, "NCBI Gene", "1")
        self.transcript = entity("transcript:1", BioEntityType.TRANSCRIPT, "Ensembl", "ENST000001")
        self.protein = entity("protein:1", BioEntityType.PROTEIN, "UniProt", "P12345")
        self.disease = entity("disease:1", BioEntityType.DISEASE, "MONDO", "MONDO:0000001")
        self.pathway = entity("pathway:1", BioEntityType.PATHWAY, "Reactome", "R-HSA-1")
        self.graph = BioKnowledgeGraph(entities=[
            self.gene, self.transcript, self.protein, self.disease, self.pathway
        ])

    def test_adds_typed_evidence_backed_relations(self):
        self.graph.add_relation(BioRelation(
            "r1", BioRelationType.GENE_TRANSCRIPT, "gene:1", "transcript:1", (evidence(),)
        ))
        self.graph.add_relation(BioRelation(
            "r2", BioRelationType.TRANSCRIPT_PROTEIN, "transcript:1", "protein:1", (evidence(),)
        ))
        self.graph.add_relation(BioRelation(
            "r3", BioRelationType.PROTEIN_DISEASE, "protein:1", "disease:1", (evidence(),)
        ))
        self.graph.add_relation(BioRelation(
            "r4", BioRelationType.GENE_PATHWAY, "gene:1", "pathway:1", (evidence(),)
        ))
        self.graph.add_relation(BioRelation(
            "r5", BioRelationType.PROTEIN_PATHWAY, "protein:1", "pathway:1", (evidence(),)
        ))
        self.assertEqual(len(self.graph.relations), 5)

    def test_rejects_missing_relation_endpoint(self):
        relation = BioRelation(
            "r1", BioRelationType.GENE_TRANSCRIPT, "gene:1", "missing", (evidence(),)
        )
        with self.assertRaisesRegex(ValueError, "endpoints"):
            self.graph.add_relation(relation)

    def test_rejects_wrong_endpoint_types(self):
        relation = BioRelation(
            "r1", BioRelationType.GENE_TRANSCRIPT, "gene:1", "protein:1", (evidence(),)
        )
        with self.assertRaisesRegex(ValueError, "requires"):
            self.graph.add_relation(relation)

    def test_relation_requires_evidence(self):
        with self.assertRaisesRegex(ValueError, "at least one evidence"):
            BioRelation(
                "r1", BioRelationType.GENE_TRANSCRIPT, "gene:1", "transcript:1", ()
            )

    def test_evidence_requires_traceable_locator(self):
        with self.assertRaisesRegex(ValueError, "traceable locator"):
            EvidenceReference(source_database="DB", source_record_id="row-1")

    def test_external_identifier_requires_namespace_and_value(self):
        with self.assertRaises(ValueError):
            ExternalIdentifier(namespace=" ", value="123")

    def test_conflicting_entity_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Conflicting entity"):
            self.graph.add_entity(entity("gene:1", BioEntityType.GENE, "Other DB", "different"))

    def test_exact_duplicate_entity_is_idempotent(self):
        self.graph.add_entity(self.gene)
        self.assertEqual(len(self.graph.entities), 5)

    def test_neighbors_and_relations_for_entity(self):
        self.graph.add_relation(BioRelation(
            "r1", BioRelationType.GENE_TRANSCRIPT, "gene:1", "transcript:1", (evidence(),)
        ))
        self.assertEqual(self.graph.neighbors("gene:1"), (self.transcript,))
        self.assertEqual(len(self.graph.relations_for("gene:1")), 1)

    def test_deterministic_json_round_trip(self):
        self.graph.add_relation(BioRelation(
            "r1", BioRelationType.GENE_TRANSCRIPT, "gene:1", "transcript:1", (evidence(),)
        ))
        serialized = self.graph.to_json()
        restored = BioKnowledgeGraph.from_json(serialized)
        self.assertEqual(restored.to_json(), serialized)
        self.assertEqual(len(restored.entities), 5)
        self.assertEqual(len(restored.relations), 1)

    def test_rejects_unsupported_schema_version(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            BioKnowledgeGraph.from_dict({"schema_version": "99.0"})

    def test_rejects_self_relation(self):
        with self.assertRaisesRegex(ValueError, "Self-relations"):
            BioRelation(
                "r1", BioRelationType.GENE_TRANSCRIPT, "same", "same", (evidence(),)
            )


if __name__ == "__main__":
    unittest.main()
