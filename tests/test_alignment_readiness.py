from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from genome_data.schema import BioTextRecord, EntityReference, Modality, SequenceMetadata, SequenceRecord
from genome_knowledge.alignment_dataset import build_alignment_dataset
from genome_knowledge.alignment import ModalityEntityBinding, build_graph_alignment_pairs
from genome_knowledge.alignment_materialization import materialize_real_data_alignment
from genome_knowledge.alignment_readiness import audit_real_data_alignment_readiness
from genome_knowledge.graph import (
    BioEntity, BioEntityType, BioKnowledgeGraph, BioRelation, BioRelationType,
    EvidenceReference, ExternalIdentifier,
)


class AlignmentReadinessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.graph_path = self.root / "graph.json"
        entities = [
            BioEntity("g1", BioEntityType.GENE, (ExternalIdentifier("NCBI Gene", "1"),)),
            BioEntity("t1", BioEntityType.TRANSCRIPT, (ExternalIdentifier("Ensembl", "T1"),)),
            BioEntity("p1", BioEntityType.PROTEIN, (ExternalIdentifier("UniProt", "P1"),)),
            BioEntity("d1", BioEntityType.DISEASE, (ExternalIdentifier("MONDO", "D1"),)),
        ]
        evidence = (EvidenceReference("Ensembl", "T1", source_url="https://example.org/T1"),)
        graph = BioKnowledgeGraph(entities, [
            BioRelation("r1", BioRelationType.GENE_TRANSCRIPT, "g1", "t1", evidence),
            BioRelation("r2", BioRelationType.TRANSCRIPT_PROTEIN, "t1", "p1", evidence),
            BioRelation("r3", BioRelationType.PROTEIN_DISEASE, "p1", "d1", evidence),
        ])
        self.graph_path.write_text(graph.to_json(), encoding="utf-8")
        self.records = {}
        source_records = {
            "dna": [SequenceRecord("dna-1", Modality.DNA, EntityReference("gene", "g1"), "ACGT", SequenceMetadata(4), split="train"),
                    SequenceRecord("dna-2", Modality.DNA, EntityReference("gene", "g1"), "TGCA", SequenceMetadata(4), split="train")],
            "rna": [SequenceRecord("rna-1", Modality.RNA, EntityReference("transcript", "t1"), "ACGU", SequenceMetadata(4), split="train"),
                    SequenceRecord("rna-2", Modality.RNA, EntityReference("transcript", "t1"), "UGCA", SequenceMetadata(4), split="train")],
            "protein": [SequenceRecord("protein-1", Modality.PROTEIN, EntityReference("protein", "p1"), "ACDE", SequenceMetadata(4), split="train"),
                        SequenceRecord("protein-2", Modality.PROTEIN, EntityReference("protein", "p1"), "EDCA", SequenceMetadata(4), split="train")],
            "text": [BioTextRecord("text-1", "A gene study", split="train"),
                     BioTextRecord("text-2", "Another gene study", split="train")],
        }
        for modality, items in source_records.items():
            path = self.root / f"{modality}.jsonl"
            rows = []
            for item in items:
                if isinstance(item, SequenceRecord):
                    rows.append(item.to_dict())
                else:
                    rows.append({"record_id": item.record_id, "text": item.text, "split": item.split})
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            self.records[modality] = path
        self.bindings_path = self.root / "bindings.jsonl"
        self.bindings = [
            {"record_id": "dna-1", "modality": "dna", "entity_id": "g1"},
            {"record_id": "dna-2", "modality": "dna", "entity_id": "g1"},
            {"record_id": "rna-1", "modality": "rna", "entity_id": "t1"},
            {"record_id": "rna-2", "modality": "rna", "entity_id": "t1"},
            {"record_id": "protein-1", "modality": "protein", "entity_id": "p1"},
            {"record_id": "protein-2", "modality": "protein", "entity_id": "p1"},
        ]
        self._write_bindings()
        self.alignment_path = self.root / "alignment.jsonl"
        self._materialize()

    def tearDown(self):
        self.temp.cleanup()

    def _write_bindings(self):
        self.bindings_path.write_text(
            "".join(json.dumps(row) + "\n" for row in self.bindings), encoding="utf-8"
        )

    def _materialize(self):
        materialize_real_data_alignment(
            graph_path=self.graph_path, bindings_path=self.bindings_path,
            record_paths=self.records, output_path=self.alignment_path,
        )

    def _audit(self):
        return audit_real_data_alignment_readiness(
            alignment_path=self.alignment_path, graph_path=self.graph_path,
            bindings_path=self.bindings_path, record_paths=self.records, batch_size=2,
        )

    def test_validates_materialized_pairs_and_reports_unbound_text(self):
        report = self._audit()
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["records"]["text"]["unbound_records"], 2)
        self.assertEqual(report["alignment"]["invalid_rows"], 0)
        self.assertGreater(report["alignment"]["trainable_group_count"], 0)

    def test_detects_tampered_evidence(self):
        rows = [json.loads(line) for line in self.alignment_path.read_text().splitlines()]
        rows[0]["pair"]["evidence"] = []
        self.alignment_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        report = self._audit()
        self.assertGreater(report["alignment"]["invalid_rows"], 0)
        self.assertTrue(any(item["code"] == "invalid_alignment_example" for item in report["findings"]))

    def test_detects_split_mismatch(self):
        rows = [json.loads(line) for line in self.alignment_path.read_text().splitlines()]
        rows[0]["split"] = "test"
        self.alignment_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        report = self._audit()
        self.assertGreater(report["alignment"]["invalid_rows"], 0)

    def test_detects_duplicate_example_id(self):
        rows = [json.loads(line) for line in self.alignment_path.read_text().splitlines()]
        rows.append(dict(rows[0]))
        self.alignment_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        report = self._audit()
        self.assertGreater(report["alignment"]["invalid_rows"], 0)

    def test_rejects_invalid_batch_size(self):
        with self.assertRaisesRegex(ValueError, "batch_size"):
            audit_real_data_alignment_readiness(
                alignment_path=self.alignment_path, graph_path=self.graph_path,
                bindings_path=self.bindings_path, record_paths=self.records, batch_size=1,
            )

    def test_detects_binding_to_missing_record(self):
        self.bindings.append({"record_id": "missing", "modality": "dna", "entity_id": "g1"})
        self._write_bindings()
        with self.assertRaisesRegex(ValueError, "does not resolve"):
            self._audit()


if __name__ == "__main__":
    unittest.main()
