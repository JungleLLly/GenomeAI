from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from genome_knowledge import (
    BioEntity, BioEntityType, BioKnowledgeGraph, ExternalIdentifier,
)
from genome_knowledge.snapshot import export_graph_snapshot, verify_graph_snapshot


class GraphSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.graph = BioKnowledgeGraph([
            BioEntity(
                entity_id="gene:1",
                entity_type=BioEntityType.GENE,
                identifiers=(ExternalIdentifier("NCBI Gene", "1"),),
                preferred_name="GENE1",
                attributes={"taxon": 9606},
            )
        ])

    def test_export_and_verify_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = export_graph_snapshot(self.graph, Path(temporary) / "snapshot", {"source": "test"})
            verified = verify_graph_snapshot(Path(temporary) / "snapshot")
        self.assertEqual(result.entity_count, 1)
        self.assertTrue(verified["valid"], verified)

    def test_identical_inputs_produce_identical_snapshot_id_and_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            first = Path(temporary) / "first"
            second = Path(temporary) / "second"
            one = export_graph_snapshot(self.graph, first, {"release": "test-1"})
            two = export_graph_snapshot(self.graph, second, {"release": "test-1"})
            self.assertEqual(one.snapshot_id, two.snapshot_id)
            for name in ("graph.json", "manifest.json"):
                self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())

    def test_metadata_changes_snapshot_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            one = export_graph_snapshot(self.graph, Path(temporary) / "one", {"release": "1"})
            two = export_graph_snapshot(self.graph, Path(temporary) / "two", {"release": "2"})
        self.assertNotEqual(one.snapshot_id, two.snapshot_id)

    def test_detects_graph_tampering(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "snapshot"
            export_graph_snapshot(self.graph, directory)
            with (directory / "graph.json").open("ab") as stream:
                stream.write(b" ")
            result = verify_graph_snapshot(directory)
        self.assertFalse(result["valid"])
        self.assertIn("graph_sha256_mismatch", result["findings"])

    def test_detects_manifest_tampering(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "snapshot"
            export_graph_snapshot(self.graph, directory)
            path = directory / "manifest.json"
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["entity_count"] = 999
            path.write_text(json.dumps(manifest), encoding="utf-8")
            result = verify_graph_snapshot(directory)
        self.assertFalse(result["valid"])
        self.assertIn("snapshot_id_mismatch", result["findings"])
        self.assertIn("entity_count_mismatch", result["findings"])

    def test_rejects_invalid_graph_audit_pair(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(ValueError):
                export_graph_snapshot(self.graph, Path(temporary) / "snapshot", audit_manifest={"schema_version": "bad"})

    def test_optional_audit_is_hashed_and_verified(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "snapshot"
            audit = {"schema_version": "1.0", "source_entity_to_canonical_entity": {"gene:1": "gene:1"},
                     "approved_groups": [], "rejected_group_ids": [],
                     "source_entity_count": 1, "materialized_entity_count": 1,
                     "source_relation_count": 0, "materialized_relation_count": 0,
                     "remapped_relations": [], "suppressed_self_relations": []}
            export_graph_snapshot(self.graph, directory, audit_manifest=audit)
            self.assertTrue(verify_graph_snapshot(directory)["valid"])

    def test_rejects_non_graph_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(TypeError):
                export_graph_snapshot({}, Path(temporary) / "snapshot")


if __name__ == "__main__":
    unittest.main()
