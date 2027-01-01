from __future__ import annotations

import unittest

from genome_knowledge import (
    BioEntity, BioEntityType, BioKnowledgeGraph, BioRelation, BioRelationType,
    EvidenceReference, ExternalIdentifier, materialize_graph,
)


def gene(entity_id, identifiers, name="TP53", attributes=None):
    return BioEntity(
        entity_id=entity_id, entity_type=BioEntityType.GENE,
        identifiers=tuple(ExternalIdentifier(*item) for item in identifiers),
        preferred_name=name, attributes=attributes or {},
    )


def decisions(group, canonical="gene:a", overrides=None):
    return {
        "schema_version": "1.0",
        "approved_groups": [{
            "group_id": group.group_id,
            "member_entity_ids": list(group.member_entity_ids),
            "canonical_entity_id": canonical,
            "metadata_overrides": overrides or {},
        }],
        "rejected_group_ids": [],
    }


class GraphMaterializationTests(unittest.TestCase):
    def setUp(self):
        self.graph = BioKnowledgeGraph([
            gene("gene:a", [("NCBI Gene", "1")], attributes={"species": "human"}),
            gene("gene:b", [("NCBI Gene", "1"), ("Ensembl Gene", "ENSG1")],
                 attributes={"species": "human"}),
        ])
        self.group = __import__(
            "genome_knowledge", fromlist=["plan_graph_integration"]
        ).plan_graph_integration(self.graph).candidate_groups[0]

    def test_materializes_only_explicitly_approved_group(self):
        result, audit = materialize_graph(self.graph, decisions(self.group))
        self.assertEqual(set(result.entities), {"gene:a"})
        self.assertEqual(result.entities["gene:a"].identifiers, (
            ExternalIdentifier("Ensembl Gene", "ENSG1"),
            ExternalIdentifier("NCBI Gene", "1"),
        ))
        self.assertEqual(audit["source_entity_to_canonical_entity"]["gene:b"], "gene:a")

    def test_requires_decision_for_every_candidate_group(self):
        with self.assertRaisesRegex(ValueError, "explicit decision"):
            materialize_graph(self.graph, {"schema_version": "1.0"})

    def test_requires_canonical_id_from_group(self):
        payload = decisions(self.group, canonical="gene:other")
        with self.assertRaisesRegex(ValueError, "one of the approved"):
            materialize_graph(self.graph, payload)

    def test_metadata_conflicts_require_explicit_override(self):
        conflict_graph = BioKnowledgeGraph([
            gene("gene:a", [("NCBI Gene", "1")], "TP53"),
            gene("gene:b", [("NCBI Gene", "1"), ("Ensembl Gene", "E1")], "P53"),
        ])
        group = __import__(
            "genome_knowledge", fromlist=["plan_graph_integration"]
        ).plan_graph_integration(conflict_graph).candidate_groups[0]
        with self.assertRaisesRegex(ValueError, "Metadata conflicts"):
            materialize_graph(conflict_graph, decisions(group))

    def test_explicit_metadata_override_is_applied(self):
        conflict_graph = BioKnowledgeGraph([
            gene("gene:a", [("NCBI Gene", "1")], "TP53"),
            gene("gene:b", [("NCBI Gene", "1"), ("Ensembl Gene", "E1")], "P53"),
        ])
        group = __import__(
            "genome_knowledge", fromlist=["plan_graph_integration"]
        ).plan_graph_integration(conflict_graph).candidate_groups[0]
        result, _ = materialize_graph(
            conflict_graph,
            decisions(group, overrides={"preferred_name": "TP53"}),
        )
        self.assertEqual(result.entities["gene:a"].preferred_name, "TP53")

    def test_relation_evidence_and_original_ids_are_audited(self):
        evidence = EvidenceReference(
            source_database="NCBI", source_record_id="r1",
            source_url="https://example.org/r1",
        )
        graph = BioKnowledgeGraph([
            gene("gene:a", [("NCBI Gene", "1")]),
            gene("gene:b", [("NCBI Gene", "1"), ("Ensembl Gene", "E1")]),
            BioEntity("transcript:t", BioEntityType.TRANSCRIPT,
                      (ExternalIdentifier("Ensembl Transcript", "T1"),)),
        ], [BioRelation(
            relation_id="rel:1", relation_type=BioRelationType.GENE_TRANSCRIPT,
            source_id="gene:b", target_id="transcript:t", evidence=(evidence,),
        )])
        group = __import__(
            "genome_knowledge", fromlist=["plan_graph_integration"]
        ).plan_graph_integration(graph).candidate_groups[0]
        result, audit = materialize_graph(graph, decisions(group))
        relation = next(iter(result.relations.values()))
        self.assertEqual(relation.source_id, "gene:a")
        self.assertEqual(relation.evidence, (evidence,))
        self.assertEqual(relation.qualifiers["source_relation_id"], "rel:1")
        self.assertEqual(audit["remapped_relations"][0]["source_relation_id"], "rel:1")

    def test_source_graph_is_not_mutated(self):
        before = self.graph.to_json()
        materialize_graph(self.graph, decisions(self.group))
        self.assertEqual(self.graph.to_json(), before)

    def test_rejects_unknown_group(self):
        payload = {
            "schema_version": "1.0",
            "approved_groups": [{
                "group_id": "candidate:unknown", "member_entity_ids": [],
                "canonical_entity_id": "x",
            }],
            "rejected_group_ids": [],
        }
        with self.assertRaisesRegex(ValueError, "Unknown integration"):
            materialize_graph(self.graph, payload)

    def test_rejected_group_preserves_source_entities(self):
        payload = {
            "schema_version": "1.0", "approved_groups": [],
            "rejected_group_ids": [self.group.group_id],
        }
        result, audit = materialize_graph(self.graph, payload)
        self.assertEqual(set(result.entities), set(self.graph.entities))
        self.assertEqual(audit["rejected_group_ids"], [self.group.group_id])


if __name__ == "__main__":
    unittest.main()
