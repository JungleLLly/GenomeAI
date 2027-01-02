from __future__ import annotations

import gzip
import json
from pathlib import Path
import tempfile
import unittest
import hashlib

from scripts.build_raw_fusion_dataset import IndexedFasta, build, normalize_rna_sequence


def write_gzip(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


class RawFusionDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / "raw"
        self.output = Path(self.temp.name) / "out"
        self.files = {
            "genome": self.root / "01_genome/GENCODE_v50_GRCh38/GRCh38.primary_assembly.genome.fa.gz",
            "gtf": self.root / "01_genome/GENCODE_v50_GRCh38/gencode.v50.primary_assembly.annotation.gtf.gz",
            "rna": self.root / "02_rna/GENCODE_v50/gencode.v50.pc_transcripts.fa.gz",
            "protein": self.root / "03_protein/GENCODE_v50/gencode.v50.pc_translations.fa.gz",
            "entrez": self.root / "04_gene_mapping/gencode.v50.metadata.EntrezGene.gz",
            "gene2ensembl": self.root / "04_gene_mapping/gene2ensembl.gz",
            "gene_summary": self.root / "04_gene_mapping/gene_summary.gz",
            "gene2pubmed": self.root / "04_gene_mapping/gene2pubmed.gz",
        }
        write_gzip(self.files["genome"], ">chr1 1\nATGA\nAACC\nCGGG\nTTT\n")
        write_gzip(
            self.files["gtf"],
            'chr1\tHAVANA\texon\t1\t3\t.\t+\t.\tgene_id "ENSG00000000001.1"; transcript_id "ENST00000000001.1"; gene_type "protein_coding";\n'
            'chr1\tHAVANA\texon\t7\t9\t.\t+\t.\tgene_id "ENSG00000000001.1"; transcript_id "ENST00000000001.1"; gene_type "protein_coding";\n',
        )
        write_gzip(self.files["rna"], ">ENST00000000001.1|ENSG00000000001.1|OTTO|OTTT|GENE-201|GENE|6|\nATGCCC\n")
        write_gzip(self.files["protein"], ">ENSP00000000001.1|ENST00000000001.1|ENSG00000000001.1|OTTO|OTTT|GENE-201|GENE|1\nM\n")
        write_gzip(self.files["entrez"], "ENST00000000001.1 1\n")
        write_gzip(self.files["gene2ensembl"], "#tax_id\tGeneID\tEnsembl_gene_identifier\tEnsembl_rna_identifier\n9606\t1\tENSG00000000001\tENST00000000001\n")
        write_gzip(self.files["gene_summary"], "#tax_id\tGeneID\tSummary\n9606\t1\tA test gene summary.\n")
        write_gzip(self.files["gene2pubmed"], "#tax_id\tGeneID\tPubMed_ID\n9606\t1\t12345\n")

    def tearDown(self):
        self.temp.cleanup()

    def test_normalize_rna_sequence_converts_t_to_u(self):
        self.assertEqual(normalize_rna_sequence("ATGCN"), "AUGCN")
        self.assertEqual(normalize_rna_sequence("augcn"), "AUGCN")

    def test_indexed_fasta_fetches_across_wrapped_lines(self):
        plain = self.output / "test.fa"
        plain.parent.mkdir(parents=True, exist_ok=True)
        plain.write_text(">chr1\nATGA\nAACC\nCGGG\nTTT\n", encoding="ascii")
        fasta = IndexedFasta(plain)
        try:
            self.assertEqual(fasta.fetch("chr1", 2, 10), "GAAACCCG")
        finally:
            fasta.close()

    def test_builds_raw_four_modality_records_and_evidence_pairs(self):
        report = build(self.root, self.output)
        self.assertEqual(report["record_counts"], {"dna": 1, "rna": 1, "protein": 1, "text": 1})
        self.assertEqual(report["pair_counts"], {
            "dna_rna_pairs": 1, "rna_protein_pairs": 1, "rna_text_pairs": 1
        })
        for modality in ("dna", "rna", "protein", "text"):
            rows = [json.loads(line) for line in (self.output / f"{modality}.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            self.assertIn(rows[0]["split"], {"train", "validation", "test"})
        rna_row = json.loads((self.output / "rna.jsonl").read_text().strip())
        self.assertEqual(rna_row["sequence"], "AUGCCC")
        self.assertNotIn("T", rna_row["sequence"])
        self.assertEqual(rna_row["sequence_metadata"]["length"], 6)
        self.assertEqual(
            rna_row["sequence_metadata"]["sha256"],
            hashlib.sha256("AUGCCC".encode("ascii")).hexdigest(),
        )
        pairs = [json.loads(line) for line in (self.output / "alignment.jsonl").read_text().splitlines()]
        self.assertEqual(len(pairs), 3)
        self.assertTrue(all(item["pair"]["evidence"] for item in pairs))
        text_row = json.loads((self.output / "text.jsonl").read_text().strip())
        self.assertEqual(text_row["attributes"]["pmids"], ["12345"])
        self.assertEqual(text_row["source"], "NCBI Gene gene_summary")

    def test_excludes_proteins_with_stop_symbols_and_their_alignment_pairs(self):
        write_gzip(
            self.files["protein"],
            ">ENSP00000000001.1|ENST00000000001.1|ENSG00000000001.1|OTTO|OTTT|GENE-201|GENE|1\nM*\n",
        )

        report = build(self.root, self.output)

        self.assertEqual(report["record_counts"], {"dna": 1, "rna": 1, "protein": 0, "text": 1})
        self.assertEqual(report["pair_counts"], {
            "dna_rna_pairs": 1, "rna_protein_pairs": 0, "rna_text_pairs": 1
        })
        self.assertEqual(report["quality"]["protein_records_excluded_contains_stop_symbol"], 1)
        self.assertEqual(report["quality"]["excluded_protein_records"], [{
            "protein_id": "ENSP00000000001",
            "transcript_id": "ENST00000000001",
            "gene_id": "1",
            "reason": "contains_stop_symbol",
            "stop_symbol_count": 1,
        }])
        self.assertEqual((self.output / "protein.jsonl").read_text(encoding="utf-8"), "")
        pairs = [
            json.loads(line)
            for line in (self.output / "alignment.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len(pairs), 2)
        self.assertEqual(
            {item["pair"]["relation_type"] for item in pairs},
            {"genomic_exon_sequence_to_transcript", "gene_summary_association"},
        )

    def test_missing_raw_source_fails_closed(self):
        self.files["gene_summary"].unlink()
        with self.assertRaises(FileNotFoundError):
            build(self.root, self.output)


if __name__ == "__main__":
    unittest.main()
