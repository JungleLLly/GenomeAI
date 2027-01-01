from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from genome_data.schema import (
    BioTextRecord, EntityReference, Modality, SequenceMetadata, SequenceRecord,
)
from genome_knowledge.alignment_materialization import materialize_real_data_alignment
from genome_knowledge.graph import (
    BioEntity, BioEntityType, BioKnowledgeGraph, BioRelation, BioRelationType,
    EvidenceReference, ExternalIdentifier,
)


class RealDataAlignmentMaterializationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.graph_path = self.root / "graph.json"
        graph = BioKnowledgeGraph([
            BioEntity("g1", BioEntityType.GENE, (ExternalIdentifier("NCBI Gene", "1"),)),
            BioEntity("t1", BioEntityType.TRANSCRIPT, (ExternalIdentifier("Ensembl", "T1"),)),
            BioEntity("p1", BioEntityType.PROTEIN, (ExternalIdentifier("UniProt", "P1"),)),
            BioEntity("d1", BioEntityType.DISEASE, (ExternalIdentifier("MONDO", "D1"),)),
        ], [
            BioRelation("r1", BioRelationType.GENE_TRANSCRIPT, "g1", "t1", (
                EvidenceReference("Ensembl", "T1", source_url="https://example.org/T1"),
            )),
            BioRelation("r2", BioRelationType.TRANSCRIPT_PROTEIN, "t1", "p1", (
                EvidenceReference("Ensembl", "T1", source_url="https://example.org/T1"),
            )),
            BioRelation("r3", BioRelationType.PROTEIN_DISEASE, "p1", "d1", (
                EvidenceReference("ClinVar", "V1", pmid="12345"),
            )),
        ])
        self.graph_path.write_text(graph.to_json(), encoding="utf-8")
        self.records = {}
        for modality, record in {
            "dna": SequenceRecord("dna-1", Modality.DNA, EntityReference("gene", "g1"),
                "ACGT", SequenceMetadata(4), split="train"),
            "rna": SequenceRecord("rna-1", Modality.RNA, EntityReference("transcript", "t1"),
                "ACGU", SequenceMetadata(4), split="train"),
            "protein": SequenceRecord("protein-1", Modality.PROTEIN, EntityReference("protein", "p1"),
                "ACDE", SequenceMetadata(4), split="train"),
            "text": BioTextRecord("text-1", "A gene study", split="train"),
        }.items():
            path = self.root / f"{modality}.jsonl"
            payload = record.to_dict() if isinstance(record, SequenceRecord) else {
                "record_id": record.record_id, "text": record.text, "title": record.title,
                "abstract": record.abstract, "source": record.source,
                "source_accession": record.source_accession, "split": record.split,
                "attributes": dict(record.attributes),
            }
            path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            self.records[modality] = path
        self.bindings_path = self.root / "bindings.jsonl"
        self.bindings = [
            {"record_id": "dna-1", "modality": "dna", "entity_id": "g1"},
            {"record_id": "rna-1", "modality": "rna", "entity_id": "t1"},
            {"record_id": "protein-1", "modality": "protein", "entity_id": "p1"},
        ]
        self._write_bindings()

    def tearDown(self):
        self.temp.cleanup()

    def _write_bindings(self):
        self.bindings_path.write_text(
            "".join(json.dumps(item) + "\n" for item in self.bindings), encoding="utf-8"
        )

    def _run(self):
        return materialize_real_data_alignment(
            graph_path=self.graph_path, bindings_path=self.bindings_path,
            record_paths=self.records, output_path=self.root / "alignment.jsonl",
        )

    def test_materializes_explicit_evidence_backed_pairs(self):
        report = self._run()
        rows = [json.loads(line) for line in (self.root / "alignment.jsonl").read_text().splitlines()]
        self.assertEqual(report["alignment"]["pair_count"], 2)
        self.assertEqual(report["alignment"]["split_counts"]["train"], 2)
        self.assertEqual({row["pair"]["relation_id"] for row in rows}, {"r1", "r2"})
        self.assertTrue(all(row["pair"]["evidence"] for row in rows))
        self.assertTrue(all(row["split"] == "train" for row in rows))

    def test_unbound_text_records_are_reported_not_fabricated(self):
        report = self._run()
        self.assertEqual(report["records"]["text"]["available"], 1)
        self.assertEqual(report["records"]["text"]["bound"], 0)
        self.assertEqual(report["records"]["text"]["participating_in_pairs"], 0)

    def test_rejects_binding_to_missing_record(self):
        self.bindings.append({"record_id": "missing", "modality": "dna", "entity_id": "g1"})
        self._write_bindings()
        with self.assertRaisesRegex(ValueError, "missing dna record"):
            self._run()

    def test_rejects_binding_to_unknown_graph_entity(self):
        self.bindings.append({"record_id": "dna-1", "modality": "dna", "entity_id": "missing"})
        self._write_bindings()
        with self.assertRaisesRegex(ValueError, "unknown graph entity"):
            self._run()

    def test_rejects_binding_modality_mismatch(self):
        self.bindings.append({"record_id": "dna-1", "modality": "rna", "entity_id": "t1"})
        self._write_bindings()
        with self.assertRaisesRegex(ValueError, "missing rna record"):
            self._run()

    def test_excludes_cross_split_pairs_and_reports_them(self):
        row = json.loads(self.records["rna"].read_text())
        row["split"] = "test"
        self.records["rna"].write_text(json.dumps(row) + "\n", encoding="utf-8")
        report = self._run()
        self.assertEqual(report["alignment"]["pair_count"], 1)
        self.assertEqual(report["alignment"]["cross_split_candidates_excluded"], 1)
        self.assertEqual(report["alignment"]["split_counts"]["train"], 1)

    def test_duplicate_bindings_are_idempotent(self):
        self.bindings.append(dict(self.bindings[0]))
        self._write_bindings()
        report = self._run()
        self.assertEqual(report["bindings"]["duplicate_bindings"], 1)
        self.assertEqual(report["alignment"]["pair_count"], 2)

    def test_output_is_deterministic(self):
        self._run()
        first = (self.root / "alignment.jsonl").read_bytes()
        self._run()
        self.assertEqual((self.root / "alignment.jsonl").read_bytes(), first)


if __name__ == "__main__":
    unittest.main()
