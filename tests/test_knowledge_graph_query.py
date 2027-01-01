from __future__ import annotations

import unittest

from genome_knowledge import (
    BioEntity, BioEntityType, BioKnowledgeGraph, BioRelation, BioRelationType,
    EvidenceReference, ExternalIdentifier,
)
from genome_knowledge.query import query_entities, traverse_graph


def make_entity(entity_id, kind, namespace, value, name=None, synonyms=()):
    return BioEntity(
        entity_id=entity_id,
        entity_type=kind,
        identifiers=(ExternalIdentifier(namespace, value),),
        preferred_name=name or entity_id,
        synonyms=tuple(synonyms),
    )


def make_evidence(record):
    return EvidenceReference(
        source_database="Reactome",
        source_record_id=record,
        source_url=f"https://reactome.org/content/detail/{record}",
        release="test-release",
        retrieved_at="2027-01-01T00:00:00Z",
        evidence_code="curated",
    )


class KnowledgeGraphQueryTests(unittest.TestCase):
    def setUp(self):
        self.graph = BioKnowledgeGraph([
            make_entity("gene:1", BioEntityType.GENE, "NCBI Gene", "1", "TP53", ("P53",)),
            make_entity("transcript:1", BioEntityType.TRANSCRIPT, "Ensembl", "ENST1"),
            make_entity("protein:1", BioEntityType.PROTEIN, "UniProt", "P04637", "Cellular tumor antigen p53"),
            make_entity("pathway:1", BioEntityType.PATHWAY, "Reactome", "R-HSA-1", "Cell cycle"),
            make_entity("disease:1", BioEntityType.DISEASE, "MONDO", "MONDO:1", "Example disease"),
            make_entity("gene:2", BioEntityType.GENE, "NCBI Gene", "2", "BRCA1"),
        ])
        self.graph.add_relation(BioRelation(
            "r-g-t", BioRelationType.GENE_TRANSCRIPT, "gene:1", "transcript:1", (make_evidence("r-g-t"),)
        ))
        self.graph.add_relation(BioRelation(
            "r-t-p", BioRelationType.TRANSCRIPT_PROTEIN, "transcript:1", "protein:1", (make_evidence("r-t-p"),)
        ))
        self.graph.add_relation(BioRelation(
            "r-p-path", BioRelationType.PROTEIN_PATHWAY, "protein:1", "pathway:1", (make_evidence("r-p-path"),)
        ))
        self.graph.add_relation(BioRelation(
            "r-p-d", BioRelationType.PROTEIN_DISEASE, "protein:1", "disease:1", (make_evidence("r-p-d"),)
        ))

    def test_query_by_entity_type(self):
        result = query_entities(self.graph, entity_type=BioEntityType.GENE)
        self.assertEqual([item.entity_id for item in result], ["gene:1", "gene:2"])

    def test_query_by_exact_namespace_qualified_identifier(self):
        result = query_entities(self.graph, identifier_namespace="Ensembl", identifier_value="ENST1")
        self.assertEqual([item.entity_id for item in result], ["transcript:1"])
        self.assertEqual(query_entities(self.graph, identifier_namespace="NCBI Gene", identifier_value="ENST1"), ())

    def test_query_by_name_and_synonym_case_insensitively(self):
        self.assertEqual(query_entities(self.graph, name_contains="p53")[0].entity_id, "gene:1")
        self.assertEqual(query_entities(self.graph, name_contains="CELLULAR")[0].entity_id, "protein:1")

    def test_combines_filters_and_applies_limit_deterministically(self):
        result = query_entities(self.graph, entity_type="gene", name_contains="br", limit=1)
        self.assertEqual([item.entity_id for item in result], ["gene:2"])

    def test_rejects_empty_filters_and_invalid_identifier_pair(self):
        with self.assertRaises(ValueError):
            query_entities(self.graph)
        with self.assertRaises(ValueError):
            query_entities(self.graph, identifier_namespace="NCBI Gene")

    def test_rejects_invalid_limit_and_entity_type(self):
        with self.assertRaises(ValueError):
            query_entities(self.graph, entity_type="gene", limit=0)
        with self.assertRaises(ValueError):
            query_entities(self.graph, entity_type="organism")

    def test_outgoing_traversal_returns_evidence_and_provenance(self):
        result = traverse_graph(self.graph, "gene:1", max_depth=3, direction="outgoing")
        self.assertEqual(result.reached_entity_ids, ("disease:1", "pathway:1", "protein:1", "transcript:1"))
        serialized = result.to_dict()
        relation = next(item for path in serialized["paths"] for item in path["relations"] if item["relation_id"] == "r-t-p")
        self.assertEqual(relation["evidence"][0]["source_record_id"], "r-t-p")
        self.assertEqual(relation["evidence"][0]["source_url"], "https://reactome.org/content/detail/r-t-p")

    def test_incoming_and_both_directions(self):
        incoming = traverse_graph(self.graph, "protein:1", direction="incoming")
        self.assertEqual(incoming.reached_entity_ids, ("transcript:1",))
        both = traverse_graph(self.graph, "protein:1", direction="both")
        self.assertEqual(set(both.reached_entity_ids), {"transcript:1", "pathway:1", "disease:1"})

    def test_filters_relation_and_target_types(self):
        result = traverse_graph(
            self.graph, "gene:1", max_depth=3,
            relation_types=("gene_transcript", "transcript_protein"),
            target_entity_types=("protein",),
        )
        self.assertEqual(result.reached_entity_ids, ("protein:1",))

    def test_max_depth_and_result_limit(self):
        shallow = traverse_graph(self.graph, "gene:1", max_depth=1)
        self.assertEqual(shallow.reached_entity_ids, ("transcript:1",))
        limited = traverse_graph(self.graph, "protein:1", direction="both", max_results=1)
        self.assertEqual(limited.to_dict()["path_count"], 1)

    def test_rejects_invalid_traversal_arguments(self):
        with self.assertRaises(KeyError):
            traverse_graph(self.graph, "missing")
        with self.assertRaises(ValueError):
            traverse_graph(self.graph, "gene:1", max_depth=0)
        with self.assertRaises(ValueError):
            traverse_graph(self.graph, "gene:1", direction="sideways")
        with self.assertRaises(ValueError):
            traverse_graph(self.graph, "gene:1", relation_types=("unknown",))

    def test_query_and_traversal_are_read_only(self):
        before = (self.graph.to_json(), len(self.graph.entities), len(self.graph.relations))
        query_entities(self.graph, entity_type="gene")
        traverse_graph(self.graph, "gene:1", max_depth=3)
        after = (self.graph.to_json(), len(self.graph.entities), len(self.graph.relations))
        self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main()
