from __future__ import annotations

import unittest

from genome_knowledge import (
    BioEntity, BioEntityType, BioKnowledgeGraph, BioRelation, BioRelationType,
    EvidenceReference, ExternalIdentifier, reconcile_entities,
)


def make_entity(entity_id, kind, identifiers, name=None):
    return BioEntity(
        entity_id=entity_id, entity_type=kind,
        identifiers=tuple(ExternalIdentifier(ns, value) for ns, value in identifiers),
        preferred_name=name,
    )


def make_evidence(source):
    return EvidenceReference(
        source_database=source, source_record_id="row:1",
        source_url=f"https://{source.lower()}.example/record/1",
    )


class EntityReconciliationTests(unittest.TestCase):
    def test_matches_gene_entities_by_exact_shared_ncbi_gene_id(self):
        ncbi = make_entity("gene:NCBI:7157", BioEntityType.GENE, [("NCBI Gene", "7157")], "TP53")
        ensembl = make_entity("gene:Ensembl:ENSG00000141510", BioEntityType.GENE,
                              [("Ensembl Gene", "ENSG00000141510"), ("NCBI Gene", "7157")], "TP53")
        graph = BioKnowledgeGraph([ncbi, ensembl])
        report = reconcile_entities(graph)
        self.assertEqual(report.candidate_count, 1)
        candidate = report.match_candidates[0]
        self.assertEqual(set(candidate.entity_ids), {ncbi.entity_id, ensembl.entity_id})
        self.assertEqual(candidate.shared_identifiers, (("NCBI Gene", "7157"),))
        self.assertEqual(report.conflict_count, 0)

    def test_does_not_match_on_names_or_synonyms(self):
        graph = BioKnowledgeGraph([
            make_entity("gene:a", BioEntityType.GENE, [("NCBI Gene", "1")], "TP53"),
            make_entity("gene:b", BioEntityType.GENE, [("Ensembl Gene", "ENSG1")], "TP53"),
        ])
        report = reconcile_entities(graph)
        self.assertEqual(report.candidate_count, 0)
        self.assertEqual(set(report.unmatched_entities), {"gene:a", "gene:b"})

    def test_reports_identifier_shared_by_more_than_two_entities(self):
        graph = BioKnowledgeGraph([
            make_entity("gene:a", BioEntityType.GENE, [("NCBI Gene", "7")]),
            make_entity("gene:b", BioEntityType.GENE, [("NCBI Gene", "7")]),
            make_entity("gene:c", BioEntityType.GENE, [("NCBI Gene", "7")]),
        ])
        report = reconcile_entities(graph)
        self.assertEqual(report.candidate_count, 0)
        self.assertEqual(report.conflict_count, 1)
        self.assertEqual(report.conflicts[0].reason, "identifier_shared_by_more_than_two_entities")

    def test_reports_cross_type_identifier_conflict(self):
        graph = BioKnowledgeGraph([
            make_entity("gene:a", BioEntityType.GENE, [("shared", "X")]),
            make_entity("protein:a", BioEntityType.PROTEIN, [("shared", "X")]),
        ])
        report = reconcile_entities(graph)
        self.assertEqual(report.candidate_count, 0)
        self.assertEqual(report.conflicts[0].reason, "identifier_shared_across_entity_types")

    def test_collects_adjacent_relation_evidence_as_context(self):
        gene = make_entity("gene:ncbi", BioEntityType.GENE, [("NCBI Gene", "7157")])
        ensembl = make_entity("gene:ens", BioEntityType.GENE,
                              [("Ensembl Gene", "ENSG1"), ("NCBI Gene", "7157")])
        transcript = make_entity("transcript:ens", BioEntityType.TRANSCRIPT,
                                 [("Ensembl Transcript", "ENST1")])
        relation = BioRelation(
            "r1", BioRelationType.GENE_TRANSCRIPT, ensembl.entity_id,
            transcript.entity_id, (make_evidence("Ensembl BioMart"),),
        )
        report = reconcile_entities(BioKnowledgeGraph([gene, ensembl, transcript], [relation]))
        context = report.match_candidates[0].evidence_context
        self.assertEqual(len(context), 1)
        self.assertEqual(context[0]["source_database"], "Ensembl BioMart")
        self.assertEqual(context[0]["related_entity_id"], "gene:ens")

    def test_report_is_json_serializable_and_policy_is_explicit(self):
        graph = BioKnowledgeGraph([
            make_entity("gene:a", BioEntityType.GENE, [("NCBI Gene", "1")]),
            make_entity("gene:b", BioEntityType.GENE, [("NCBI Gene", "1"), ("Ensembl Gene", "E1")]),
        ])
        payload = reconcile_entities(graph).to_dict()
        self.assertFalse(payload["policy"]["automatic_merge"])
        self.assertEqual(payload["candidate_count"], 1)

    def test_reconciliation_does_not_mutate_graph(self):
        graph = BioKnowledgeGraph([
            make_entity("gene:a", BioEntityType.GENE, [("NCBI Gene", "1")]),
            make_entity("gene:b", BioEntityType.GENE, [("NCBI Gene", "1"), ("Ensembl Gene", "E1")]),
        ])
        before = graph.to_json()
        reconcile_entities(graph)
        self.assertEqual(graph.to_json(), before)

    def test_rejects_non_graph_input(self):
        with self.assertRaisesRegex(TypeError, "BioKnowledgeGraph"):
            reconcile_entities({})


if __name__ == "__main__":
    unittest.main()
