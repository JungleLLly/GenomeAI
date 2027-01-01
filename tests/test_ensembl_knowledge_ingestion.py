from __future__ import annotations

import gzip
from io import StringIO
from pathlib import Path
import tempfile
import unittest

from genome_knowledge import BioEntityType, BioRelationType, ingest_ensembl_biomart

BIOMART = """Gene stable ID\tTranscript stable ID\tProtein stable ID\tGene name\tGene type\tTranscript type\tChromosome/scaffold name\tGene start (bp)\tGene end (bp)\tStrand\tNCBI gene (formerly Entrezgene) ID
ENSG00000121410\tENST00000263100\tENSP00000263100\tA1BG\tprotein_coding\tprotein_coding\t19\t58345178\t58353499\t1\t1
ENSG00000121410\tENST00000263101\tENSP00000263101\tA1BG\tprotein_coding\tprotein_coding\t19\t58345178\t58353499\t1\t1
ENSG00000155657\tENST00000300001\t-\tA2M\tprotein_coding\tretained_intron\t12\t9220000\t9260000\t-1\t2
ENSG00000121410\tENST00000263100\tENSP00000263100\tA1BG\tprotein_coding\tprotein_coding\t19\t58345178\t58353499\t1\t1
"""


class EnsemblIngestionTests(unittest.TestCase):
    def ingest(self):
        return ingest_ensembl_biomart(StringIO(BIOMART), release="Ensembl 113",
                                      retrieved_at="2027-01-01T00:00:00Z")

    def test_imports_gene_transcript_protein_and_edges(self):
        graph, report = self.ingest()
        self.assertEqual(report.rows_read, 4)
        self.assertEqual((report.genes_added, report.transcripts_added, report.proteins_added), (2, 3, 2))
        self.assertEqual(len(graph.relations), 5)

    def test_ncbi_gene_id_is_retained_as_external_identifier(self):
        graph, report = self.ingest()
        gene = graph.get_entity("gene:Ensembl:ENSG00000121410")
        self.assertEqual(gene.entity_type, BioEntityType.GENE)
        self.assertIn(("NCBI Gene", "1"), {(x.namespace, x.value) for x in gene.identifiers})
        self.assertEqual(report.ncbi_gene_mapping_pairs, 2)

    def test_relations_have_traceable_ensembl_evidence(self):
        graph, _ = self.ingest()
        self.assertEqual({x.relation_type for x in graph.relations.values()},
                         {BioRelationType.GENE_TRANSCRIPT, BioRelationType.TRANSCRIPT_PROTEIN})
        evidence = next(iter(graph.relations.values())).evidence[0]
        self.assertEqual(evidence.source_database, "Ensembl BioMart")
        self.assertEqual(evidence.release, "Ensembl 113")
        self.assertEqual(evidence.retrieved_at, "2027-01-01T00:00:00Z")
        self.assertTrue(evidence.source_record_id.startswith("row:"))

    def test_duplicate_rows_are_idempotent(self):
        graph, report = self.ingest()
        self.assertEqual((report.genes_added, report.transcripts_added, report.proteins_added), (2, 3, 2))
        self.assertEqual(len(graph.relations), 5)

    def test_supports_gzip_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "biomart.tsv.gz"
            with gzip.open(path, "wt", encoding="utf-8") as handle:
                handle.write(BIOMART)
            graph, report = ingest_ensembl_biomart(path, release="Ensembl 113")
        self.assertEqual(report.genes_added, 2)
        self.assertEqual(len(graph.relations), 5)

    def test_rejects_empty_input_and_release(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            ingest_ensembl_biomart(StringIO(""), release="Ensembl 113")
        with self.assertRaisesRegex(ValueError, "release"):
            ingest_ensembl_biomart(StringIO(BIOMART), release=" ")

    def test_reports_rows_without_transcripts(self):
        fixture = "Gene stable ID\tTranscript stable ID\tNCBI gene (formerly Entrezgene) ID\nENSG000001\t-\t123\n"
        graph, report = ingest_ensembl_biomart(StringIO(fixture), release="Ensembl 113")
        self.assertEqual(report.rows_without_transcript_id, 1)
        self.assertEqual(len(graph.entities), 1)
        self.assertEqual(len(graph.relations), 0)


if __name__ == "__main__":
    unittest.main()
