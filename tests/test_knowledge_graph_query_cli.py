from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from genome_knowledge import (
    BioEntity, BioEntityType, BioKnowledgeGraph, BioRelation, BioRelationType,
    EvidenceReference, ExternalIdentifier,
)
from scripts.query_knowledge_graph import main


class KnowledgeGraphQueryCLITests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.graph_path = self.root / "graph.json"
        graph = BioKnowledgeGraph([
            BioEntity(
                "gene:7157", BioEntityType.GENE,
                (ExternalIdentifier("NCBI Gene", "7157"),),
                preferred_name="TP53", synonyms=("P53",),
            ),
            BioEntity(
                "transcript:ENST1", BioEntityType.TRANSCRIPT,
                (ExternalIdentifier("Ensembl", "ENST1"),),
                preferred_name="TP53-201",
            ),
            BioEntity(
                "protein:P04637", BioEntityType.PROTEIN,
                (ExternalIdentifier("UniProt", "P04637"),),
                preferred_name="Cellular tumor antigen p53",
            ),
        ])
        evidence = EvidenceReference(
            source_database="Ensembl",
            source_record_id="ENST1",
            source_url="https://www.ensembl.org/id/ENST1",
            release="test-release",
            retrieved_at="2027-01-01T00:00:00Z",
        )
        graph.add_relation(BioRelation(
            "gene-transcript-1", BioRelationType.GENE_TRANSCRIPT,
            "gene:7157", "transcript:ENST1", (evidence,),
        ))
        graph.add_relation(BioRelation(
            "transcript-protein-1", BioRelationType.TRANSCRIPT_PROTEIN,
            "transcript:ENST1", "protein:P04637", (evidence,),
        ))
        self.graph_path.write_text(graph.to_json(), encoding="utf-8")

    def _run_cli(self, *arguments):
        stdout = io.StringIO()
        with patch("sys.argv", ["query_knowledge_graph.py", *map(str, arguments)]):
            with contextlib.redirect_stdout(stdout):
                exit_code = main()
        return exit_code, stdout.getvalue()

    def test_query_prints_json_to_stdout_by_default(self):
        code, output = self._run_cli(
            "--graph", self.graph_path, "query",
            "--identifier-namespace", "NCBI Gene", "--identifier-value", "7157",
        )
        payload = json.loads(output)
        self.assertEqual(code, 0)
        self.assertEqual(payload["count"], 1)
        self.assertEqual(payload["entities"][0]["preferred_name"], "TP53")

    def test_query_writes_json_file_and_creates_parent_directory(self):
        destination = self.root / "nested" / "results" / "genes.json"
        code, output = self._run_cli(
            "--graph", self.graph_path, "query",
            "--entity-type", "gene", "--name-contains", "p53",
            "--output", destination,
        )
        self.assertEqual(code, 0)
        self.assertEqual(output, "")
        payload = json.loads(destination.read_text(encoding="utf-8"))
        self.assertEqual(payload["entities"][0]["entity_id"], "gene:7157")
        self.assertTrue(destination.read_text(encoding="utf-8").endswith("\n"))

    def test_traversal_prints_evidence_and_provenance(self):
        code, output = self._run_cli(
            "--graph", self.graph_path, "traverse",
            "--start", "gene:7157", "--max-depth", "2",
            "--direction", "outgoing",
        )
        payload = json.loads(output)
        self.assertEqual(code, 0)
        self.assertEqual(payload["reached_entity_ids"], ["protein:P04637", "transcript:ENST1"])
        relation = next(
            relation
            for path in payload["paths"]
            for relation in path["relations"]
            if relation["relation_id"] == "transcript-protein-1"
        )
        self.assertEqual(relation["evidence"][0]["source_record_id"], "ENST1")
        self.assertEqual(relation["evidence"][0]["source_url"], "https://www.ensembl.org/id/ENST1")

    def test_traversal_writes_json_file(self):
        destination = self.root / "paths.json"
        code, output = self._run_cli(
            "--graph", self.graph_path, "traverse",
            "--start", "gene:7157", "--max-depth", "2",
            "--relation-type", "gene_transcript",
            "--relation-type", "transcript_protein",
            "--output", destination,
        )
        self.assertEqual(code, 0)
        self.assertEqual(output, "")
        payload = json.loads(destination.read_text(encoding="utf-8"))
        self.assertEqual(payload["path_count"], 2)
        self.assertEqual(payload["paths"][0]["depth"], 1)

    def test_query_requires_at_least_one_filter(self):
        with patch("sys.argv", [
            "query_knowledge_graph.py", "--graph", str(self.graph_path), "query",
        ]):
            with self.assertRaises(ValueError):
                main()

    def test_invalid_start_entity_is_reported(self):
        with patch("sys.argv", [
            "query_knowledge_graph.py", "--graph", str(self.graph_path),
            "traverse", "--start", "gene:missing",
        ]):
            with self.assertRaises(KeyError):
                main()


if __name__ == "__main__":
    unittest.main()
