from __future__ import annotations

import unittest

from genome_knowledge import (
    BioEntity, BioEntityType, BioKnowledgeGraph, ExternalIdentifier,
    plan_graph_integration, reconcile_entities,
)


def entity(entity_id, kind, identifiers, name=None, attributes=None):
    return BioEntity(
        entity_id=entity_id,
        entity_type=kind,
        identifiers=tuple(ExternalIdentifier(ns, value) for ns, value in identifiers),
        preferred_name=name,
        attributes=attributes or {},
    )


class GraphIntegrationPlanTests(unittest.TestCase):
    def test_creates_review_group_for_exact_shared_identifier(self):
        graph = BioKnowledgeGraph([
            entity("gene:NCBI:7157", BioEntityType.GENE, [("NCBI Gene", "7157")], "TP53"),
            entity("gene:Ensembl:ENSG1", BioEntityType.GENE,
                   [("Ensembl Gene", "ENSG1"), ("NCBI Gene", "7157")], "TP53"),
        ])
        plan = plan_graph_integration(graph)
        self.assertEqual(plan.candidate_group_count, 1)
        group = plan.candidate_groups[0]
        self.assertEqual(group.member_entity_ids, ("gene:Ensembl:ENSG1", "gene:NCBI:7157"))
        self.assertEqual(group.shared_identifiers, (("NCBI Gene", "7157"),))
        self.assertFalse(plan.to_dict()["policy"]["automatic_merge"])

    def test_reports_metadata_differences_without_overwriting(self):
        graph = BioKnowledgeGraph([
            entity("gene:a", BioEntityType.GENE, [("NCBI Gene", "1")], "TP53", {"source": "NCBI"}),
            entity("gene:b", BioEntityType.GENE,
                   [("NCBI Gene", "1"), ("Ensembl Gene", "E1")], "P53", {"source": "Ensembl"}),
        ])
        before = graph.to_json()
        plan = plan_graph_integration(graph)
        self.assertEqual(plan.candidate_groups[0].metadata_differences, ("attributes", "preferred_name"))
        self.assertEqual(graph.to_json(), before)

    def test_excludes_entity_in_multiple_candidate_pairs(self):
        graph = BioKnowledgeGraph([
            entity("gene:a", BioEntityType.GENE, [("NCBI Gene", "1"), ("Ensembl Gene", "E1")]),
            entity("gene:b", BioEntityType.GENE, [("NCBI Gene", "1"), ("Other ID", "X")]),
            entity("gene:c", BioEntityType.GENE, [("Other ID", "X")]),
        ])
        plan = plan_graph_integration(graph)
        self.assertEqual(plan.candidate_group_count, 0)
        self.assertEqual(plan.excluded_candidate_count, 2)
        self.assertTrue(any(
            item["reason"] == "entity_appears_in_multiple_candidate_pairs"
            for item in plan.identifier_conflicts
        ))

    def test_preserves_reconciliation_identifier_conflicts(self):
        graph = BioKnowledgeGraph([
            entity("gene:a", BioEntityType.GENE, [("NCBI Gene", "7")]),
            entity("gene:b", BioEntityType.GENE, [("NCBI Gene", "7")]),
            entity("gene:c", BioEntityType.GENE, [("NCBI Gene", "7")]),
        ])
        plan = plan_graph_integration(graph)
        self.assertEqual(plan.candidate_group_count, 0)
        self.assertEqual(plan.conflict_count, 1)
        self.assertEqual(plan.identifier_conflicts[0]["reason"],
                         "identifier_shared_by_more_than_two_entities")

    def test_rejects_candidate_that_references_missing_entity(self):
        graph = BioKnowledgeGraph([
            entity("gene:a", BioEntityType.GENE, [("NCBI Gene", "1")]),
        ])
        report = reconcile_entities(graph)
        from genome_knowledge.reconciliation import EntityMatchCandidate, ReconciliationReport
        invalid = ReconciliationReport(
            entities_examined=2, identifiers_examined=2,
            match_candidates=(EntityMatchCandidate(
                "gene", ("gene:a", "gene:missing"), (("NCBI Gene", "1"),), ()
            ),),
            conflicts=(), unmatched_entities=(),
        )
        with self.assertRaisesRegex(ValueError, "absent from the graph"):
            plan_graph_integration(graph, invalid)

    def test_rejects_non_graph_input(self):
        with self.assertRaisesRegex(TypeError, "BioKnowledgeGraph"):
            plan_graph_integration({})

    def test_plan_is_deterministic_and_json_serializable(self):
        graph = BioKnowledgeGraph([
            entity("gene:b", BioEntityType.GENE, [("NCBI Gene", "1"), ("Ensembl Gene", "E1")]),
            entity("gene:a", BioEntityType.GENE, [("NCBI Gene", "1")]),
        ])
        first = plan_graph_integration(graph).to_dict()
        second = plan_graph_integration(graph).to_dict()
        self.assertEqual(first, second)
        import json
        json.dumps(first)
