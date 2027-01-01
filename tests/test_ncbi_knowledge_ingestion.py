from __future__ import annotations

import gzip
from io import StringIO
from pathlib import Path
import tempfile
import unittest

from genome_knowledge import (
    BioEntityType,
    BioRelationType,
    ingest_ncbi_gene_files,
)


GENE_INFO = """#tax_id\tGeneID\tSymbol\tLocusTag\tSynonyms\tdbXrefs\tchromosome\tmap_location\tdescription\ttype_of_gene\tSymbol_from_nomenclature_authority\tFull_name_from_nomenclature_authority\tNomenclature_status\tOther_designations\tModification_date\tFeature_type
9606\t1\tA1BG\t-\tA1B|ABG\tMIM:138670\t19\t19q13.43\talpha-1-B glycoprotein\tprotein-coding\t-\t-\t-\t-\t20260101\t-
10090\t2\tGm2\t-\t-\t-\t1\t-\tmouse gene\tprotein-coding\t-\t-\t-\t-\t20260101\t-
9606\t3\tA2M\t-\t-\t-\t12\t-\talpha-2-macroglobulin\tprotein-coding\t-\t-\t-\t-\t20260101\t-
"""

GENE2ENSEMBL = """#tax_id\tGeneID\tEnsembl_gene_identifier\tRNA_nucleotide_accession.version\tprotein_accession.version\tEnsembl_rna_identifier\tEnsembl_protein_identifier
9606\t1\tENSG00000121410\tNM_130786.4\tNP_570602.2\tENST00000263100\tENSP00000263100
9606\t1\tENSG00000121410\tNM_130786.4\tNP_570602.2\tENST00000263100\tENSP00000263100
9606\t3\t-\tNM_000014.6\tNP_000005.3\t-\t-
10090\t2\tENSMUSG00000000001\tNM_001001130.2\tNP_001001130.1\tENSMUST00000000001\tENSMUSP00000000001
"""


class NCBIIngestionTests(unittest.TestCase):
    def ingest(self):
        return ingest_ncbi_gene_files(
            StringIO(GENE_INFO),
            StringIO(GENE2ENSEMBL),
            tax_id="9606",
            release="NCBI Gene 2026",
            retrieved_at="2027-01-01T00:00:00Z",
        )

    def test_ingests_human_genes_and_relationships(self):
        graph, report = self.ingest()
        self.assertEqual(report.gene_rows, 2)
        self.assertEqual(report.mapping_rows, 3)
        self.assertEqual(report.genes_added, 2)
        self.assertEqual(report.transcripts_added, 2)
        self.assertEqual(report.proteins_added, 2)
        self.assertEqual(report.gene_transcript_edges_added, 2)
        self.assertEqual(report.transcript_protein_edges_added, 2)
        self.assertEqual(len(graph.entities), 6)
        self.assertEqual(len(graph.relations), 4)

    def test_gene_identifiers_and_metadata_are_preserved(self):
        graph, _ = self.ingest()
        gene = graph.get_entity("gene:NCBI:1")
        self.assertEqual(gene.entity_type, BioEntityType.GENE)
        self.assertEqual(gene.preferred_name, "A1BG")
        self.assertEqual(gene.synonyms, ("A1B", "ABG"))
        self.assertIn(
            ("Ensembl Gene", "ENSG00000121410"),
            {(item.namespace, item.value) for item in gene.identifiers},
        )
        self.assertEqual(gene.attributes["chromosome"], "19")

    def test_gene_transcript_and_transcript_protein_edges_have_evidence(self):
        graph, _ = self.ingest()
        relations = tuple(graph.relations.values())
        self.assertTrue(all(relation.evidence for relation in relations))
        self.assertEqual(
            {relation.relation_type for relation in relations},
            {BioRelationType.GENE_TRANSCRIPT, BioRelationType.TRANSCRIPT_PROTEIN},
        )
        evidence = relations[0].evidence[0]
        self.assertEqual(evidence.source_database, "NCBI gene2ensembl")
        self.assertEqual(evidence.release, "NCBI Gene 2026")
        self.assertEqual(evidence.retrieved_at, "2027-01-01T00:00:00Z")

    def test_taxonomy_filter_excludes_non_human_records(self):
        graph, report = self.ingest()
        self.assertNotIn("gene:NCBI:2", graph.entities)
        self.assertEqual(report.skipped_taxonomy_rows, 2)

    def test_duplicate_mapping_rows_do_not_duplicate_edges(self):
        graph, _ = self.ingest()
        self.assertEqual(len(graph.relations), 4)

    def test_supports_gzip_input_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            gene_path = Path(directory) / "gene_info.tsv.gz"
            mapping_path = Path(directory) / "gene2ensembl.gz"
            with gzip.open(gene_path, "wt", encoding="utf-8") as handle:
                handle.write(GENE_INFO)
            with gzip.open(mapping_path, "wt", encoding="utf-8") as handle:
                handle.write(GENE2ENSEMBL)
            graph, report = ingest_ncbi_gene_files(gene_path, mapping_path)
        self.assertEqual(report.genes_added, 3)
        self.assertEqual(len(graph.relations), 4)

    def test_empty_taxonomy_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "tax_id"):
            ingest_ncbi_gene_files(StringIO(GENE_INFO), StringIO(GENE2ENSEMBL), tax_id=" ")

    def test_empty_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            ingest_ncbi_gene_files(StringIO(""), StringIO(GENE2ENSEMBL))


if __name__ == "__main__":
    unittest.main()
