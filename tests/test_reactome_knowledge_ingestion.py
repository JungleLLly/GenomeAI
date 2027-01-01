from __future__ import annotations

import gzip
from io import StringIO
from pathlib import Path
import tempfile
import unittest

from genome_knowledge import BioEntityType, BioRelationType, ingest_reactome_files

PATHWAYS = (
    "R-HSA-1\tSignal transduction\tHomo sapiens\n"
    "R-HSA-2\tMetabolism\tHomo sapiens\n"
    "R-MMU-1\tMouse pathway\tMus musculus\n"
)
NCBI = (
    "7157\tR-HSA-1\thttps://reactome.org/content/detail/R-HSA-1\tSignal transduction\tIEA\tHomo sapiens\n"
    "7157\tR-HSA-1\thttps://reactome.org/content/detail/R-HSA-1\tSignal transduction\tIEA\tHomo sapiens\n"
    "9999\tR-HSA-2\thttps://reactome.org/content/detail/R-HSA-2\tMetabolism\tTAS\tHomo sapiens\n"
    "1234\tR-MMU-1\thttps://reactome.org/content/detail/R-MMU-1\tMouse pathway\tIEA\tMus musculus\n"
)
UNIPROT = (
    "P04637\tR-HSA-1\thttps://reactome.org/content/detail/R-HSA-1\tSignal transduction\tTAS\tHomo sapiens\n"
    "Q9Y6K9\tR-HSA-2\thttps://reactome.org/content/detail/R-HSA-2\tMetabolism\tIEA\tHomo sapiens\n"
)


class ReactomeIngestionTests(unittest.TestCase):
    def ingest(self):
        return ingest_reactome_files(
            StringIO(PATHWAYS), ncbi_mapping=StringIO(NCBI),
            uniprot_mapping=StringIO(UNIPROT), release="Reactome V99",
            retrieved_at="2027-01-01T00:00:00Z",
        )

    def test_imports_pathways_genes_proteins_and_edges(self):
        graph, report = self.ingest()
        self.assertEqual((report.pathways_added, report.genes_added, report.proteins_added), (2, 2, 2))
        self.assertEqual((report.gene_pathway_edges_added, report.protein_pathway_edges_added), (2, 2))
        self.assertEqual(len(graph.relations), 4)
        self.assertEqual({r.relation_type for r in graph.relations.values()},
                         {BioRelationType.GENE_PATHWAY, BioRelationType.PROTEIN_PATHWAY})

    def test_species_filter(self):
        graph, report = self.ingest()
        self.assertNotIn("pathway:Reactome:R-MMU-1", graph.entities)
        self.assertEqual(report.skipped_species_rows, 1)

    def test_pathway_metadata_and_identifier(self):
        graph, _ = self.ingest()
        pathway = graph.get_entity("pathway:Reactome:R-HSA-1")
        self.assertEqual(pathway.entity_type, BioEntityType.PATHWAY)
        self.assertEqual(pathway.preferred_name, "Signal transduction")
        self.assertEqual(pathway.attributes["species"], "Homo sapiens")
        self.assertEqual({(x.namespace, x.value) for x in pathway.identifiers}, {("Reactome", "R-HSA-1")})

    def test_evidence_retains_source_release_timestamp_and_code(self):
        graph, _ = self.ingest()
        evidence = next(iter(graph.relations.values())).evidence[0]
        self.assertIn(evidence.source_database, {"NCBI2Reactome", "UniProt2Reactome"})
        self.assertTrue(evidence.source_record_id.startswith("row:"))
        self.assertIn("reactome.org", evidence.source_url)
        self.assertEqual(evidence.release, "Reactome V99")
        self.assertEqual(evidence.retrieved_at, "2027-01-01T00:00:00Z")
        self.assertIn(evidence.evidence_code, {"IEA", "TAS"})

    def test_duplicate_rows_do_not_duplicate_edges(self):
        graph, report = self.ingest()
        self.assertEqual(report.gene_pathway_edges_added, 2)
        self.assertEqual(len(graph.relations), 4)

    def test_mapping_without_pathway_metadata_is_explicit(self):
        graph, report = ingest_reactome_files(
            StringIO("R-HSA-1\tKnown\tHomo sapiens\n"),
            ncbi_mapping=StringIO("123\tR-HSA-404\thttps://reactome.org/content/detail/R-HSA-404\tUnknown pathway\tIEA\tHomo sapiens\n"),
            release="V99",
        )
        pathway = graph.get_entity("pathway:Reactome:R-HSA-404")
        self.assertTrue(pathway.attributes["metadata_missing"])
        self.assertEqual(pathway.preferred_name, "Unknown pathway")
        self.assertEqual(report.mapping_pathways_missing_metadata, 1)

    def test_supports_gzip_pathway_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ReactomePathways.txt.gz"
            with gzip.open(path, "wt", encoding="utf-8") as handle:
                handle.write(PATHWAYS)
            graph, report = ingest_reactome_files(path, release="V99")
        self.assertEqual(report.pathways_added, 2)
        self.assertEqual(len(graph.relations), 0)

    def test_rejects_empty_release_and_species(self):
        with self.assertRaisesRegex(ValueError, "release"):
            ingest_reactome_files(StringIO(PATHWAYS), release=" ")
        with self.assertRaisesRegex(ValueError, "species"):
            ingest_reactome_files(StringIO(PATHWAYS), species=" ", release="V99")

    def test_reports_invalid_mapping_rows(self):
        _, report = ingest_reactome_files(
            StringIO(PATHWAYS), ncbi_mapping=StringIO("short\trow\n"), release="V99"
        )
        self.assertEqual(report.skipped_invalid_mapping_rows, 1)


if __name__ == "__main__":
    unittest.main()
