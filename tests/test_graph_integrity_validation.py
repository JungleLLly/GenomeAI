from __future__ import annotations

import unittest

from genome_knowledge import (
    BioEntity, BioEntityType, BioKnowledgeGraph, BioRelation, BioRelationType,
    EvidenceReference, ExternalIdentifier, validate_graph_integrity,
)
from genome_knowledge.integration import plan_graph_integration
from genome_knowledge.materialization import materialize_graph


def gene(entity_id, identifiers):
    return BioEntity(
        entity_id=entity_id,
        entity_type=BioEntityType.GENE,
        identifiers=tuple(ExternalIdentifier(*item) for item in identifiers),
        preferred_name="TP53",
    )


class GraphIntegrityValidationTests(unittest.TestCase):
    def setUp(self):
        evidence = EvidenceReference(
            source_database="NCBI", source_record_id="record:1",
            source_url="https://example.org/record/1",
        )
        self.graph = BioKnowledgeGraph([
            gene("gene:1", [("NCBI Gene", "1")]),
            BioEntity("transcript:1", BioEntityType.TRANSCRIPT,
                      (ExternalIdentifier("Ensembl Transcript", "T1"),)),
        ], [BioRelation(
            relation_id="relation:1",
            relation_type=BioRelationType.GENE_TRANSCRIPT,
            source_id="gene:1", target_id="transcript:1",
            evidence=(evidence,),
        )])

    def test_valid_graph_has_no_findings(self):
        report = validate_graph_integrity(self.graph)
        self.assertTrue(report.valid)
        self.assertEqual(report.error_count, 0)
        self.assertEqual(report.findings, ())

    def test_detects_dictionary_entity_key_mismatch(self):
        entity = self.graph.entities.pop("gene:1")
        self.graph.entities["wrong-key"] = entity
        report = validate_graph_integrity(self.graph)
        self.assertIn("entity_key_mismatch", {item.code for item in report.findings})

    def test_detects_missing_relation_endpoint_after_in_memory_corruption(self):
        relation = self.graph.relations["relation:1"]
        object.__setattr__(relation, "target_id", "missing:entity")
        report = validate_graph_integrity(self.graph)
        self.assertIn("missing_relation_endpoint", {item.code for item in report.findings})

    def test_detects_relation_endpoint_type_mismatch(self):
        relation = self.graph.relations["relation:1"]
        object.__setattr__(relation, "relation_type", BioRelationType.TRANSCRIPT_PROTEIN)
        report = validate_graph_integrity(self.graph)
        self.assertIn("relation_endpoint_type_mismatch", {item.code for item in report.findings})

    def test_detects_missing_evidence(self):
        relation = self.graph.relations["relation:1"]
        object.__setattr__(relation, "evidence", ())
        report = validate_graph_integrity(self.graph)
        self.assertIn("relation_without_evidence", {item.code for item in report.findings})

    def test_rejects_non_graph_input(self):
        with self.assertRaises(TypeError):
            validate_graph_integrity({})

    def test_validates_materialization_audit_manifest(self):
        source = BioKnowledgeGraph([
            gene("gene:a", [("NCBI Gene", "7")]),
            gene("gene:b", [("NCBI Gene", "7"), ("Ensembl Gene", "ENSG7")]),
        ])
        group = plan_graph_integration(source).candidate_groups[0]
        decisions = {
            "schema_version": "1.0",
            "approved_groups": [{
                "group_id": group.group_id,
                "member_entity_ids": list(group.member_entity_ids),
                "canonical_entity_id": "gene:a",
                "metadata_overrides": {},
            }],
            "rejected_group_ids": [],
        }
        materialized, audit = materialize_graph(source, decisions)
        report = validate_graph_integrity(materialized, audit)
        self.assertTrue(report.valid, report.to_dict())

    def test_reports_materialized_entity_count_mismatch(self):
        source = BioKnowledgeGraph([
            gene("gene:a", [("NCBI Gene", "7")]),
            gene("gene:b", [("NCBI Gene", "7"), ("Ensembl Gene", "ENSG7")]),
        ])
        group = plan_graph_integration(source).candidate_groups[0]
        decisions = {
            "schema_version": "1.0",
            "approved_groups": [{
                "group_id": group.group_id,
                "member_entity_ids": list(group.member_entity_ids),
                "canonical_entity_id": "gene:a",
                "metadata_overrides": {},
            }],
            "rejected_group_ids": [],
        }
        materialized, audit = materialize_graph(source, decisions)
        broken_audit = dict(audit)
        broken_audit["materialized_entity_count"] = 999
        report = validate_graph_integrity(materialized, broken_audit)
        self.assertIn("materialized_entity_count_mismatch", {item.code for item in report.findings})

    def test_reports_missing_mapping_target(self):
        source = BioKnowledgeGraph([
            gene("gene:a", [("NCBI Gene", "7")]),
            gene("gene:b", [("NCBI Gene", "7"), ("Ensembl Gene", "ENSG7")]),
        ])
        group = plan_graph_integration(source).candidate_groups[0]
        decisions = {
            "schema_version": "1.0",
            "approved_groups": [{
                "group_id": group.group_id,
                "member_entity_ids": list(group.member_entity_ids),
                "canonical_entity_id": "gene:a",
                "metadata_overrides": {},
            }],
            "rejected_group_ids": [],
        }
        materialized, audit = materialize_graph(source, decisions)
        broken_audit = dict(audit)
        broken_audit["source_entity_to_canonical_entity"] = {"gene:b": "missing"}
        report = validate_graph_integrity(materialized, broken_audit)
        self.assertIn("mapping_target_missing", {item.code for item in report.findings})

    def test_validation_is_read_only(self):
        before = self.graph.to_json()
        validate_graph_integrity(self.graph)
        self.assertEqual(self.graph.to_json(), before)


if __name__ == "__main__":
    unittest.main()
