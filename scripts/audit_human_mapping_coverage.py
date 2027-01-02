import gzip
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(r"E:\GenomeAIData")
OUT = ROOT / "05_audit"
OUT.mkdir(parents=True, exist_ok=True)

TAX_ID = "9606"

FILES = {
    "gtf": ROOT / "01_genome/GENCODE_v50_GRCh38/gencode.v50.primary_assembly.annotation.gtf.gz",
    "rna_fasta": ROOT / "02_rna/GENCODE_v50/gencode.v50.pc_transcripts.fa.gz",
    "protein_fasta": ROOT / "03_protein/GENCODE_v50/gencode.v50.pc_translations.fa.gz",
    "entrez": ROOT / "04_gene_mapping/gencode.v50.metadata.EntrezGene.gz",
    "refseq": ROOT / "04_gene_mapping/gencode.v50.metadata.RefSeq.gz",
    "swissprot": ROOT / "04_gene_mapping/gencode.v50.metadata.SwissProt.gz",
    "gene2accession": ROOT / "04_gene_mapping/gene2accession.gz",
    "gene2refseq": ROOT / "04_gene_mapping/gene2refseq.gz",
    "gene2pubmed": ROOT / "04_gene_mapping/gene2pubmed.gz",
}

def open_text(path):
    return gzip.open(path, "rt", encoding="utf-8", errors="replace")

def audit_fasta(path, modality):
    records = 0
    identifiers = set()
    genes = set()
    transcripts = set()

    with open_text(path) as f:
        for line in f:
            if not line.startswith(">"):
                continue

            records += 1
            header = line[1:].strip()
            fields = header.split("|")

            if modality == "rna":
                transcript_id = fields[0].split(".")[0]
                identifiers.add(transcript_id)

                if len(fields) > 1:
                    genes.add(fields[1].split(".")[0])

            elif modality == "protein":
                protein_id = fields[0].split(".")[0]
                identifiers.add(protein_id)

                if len(fields) > 1:
                    transcripts.add(fields[1].split(".")[0])

                if len(fields) > 2:
                    genes.add(fields[2].split(".")[0])

    return {
        "records": records,
        "unique_identifiers": len(identifiers),
        "unique_gene_ids": len(genes),
        "unique_transcript_ids": len(transcripts),
    }

def audit_gencode_mapping(path, kind):
    rows = 0
    transcript_ids = set()
    gene_ids = set()
    external_ids = set()

    with open_text(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) < 2:
                continue

            transcript = parts[0].split(".")[0]
            transcript_ids.add(transcript)
            rows += 1

            if kind == "entrez":
                gene_ids.add(parts[1])

            elif kind == "refseq":
                for value in parts[1:3]:
                    if value != "-":
                        external_ids.add(value)

            elif kind == "swissprot":
                for value in parts[1:]:
                    if value != "-":
                        external_ids.add(value)

    return {
        "rows": rows,
        "unique_transcripts": len(transcript_ids),
        "unique_gene_ids": len(gene_ids),
        "unique_external_ids": len(external_ids),
    }

def audit_ncbi_table(path, kind):
    rows = 0
    genes = set()
    rna_accessions = set()
    protein_accessions = set()
    pmids = set()
    malformed = 0

    with open_text(path) as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue

            parts = line.rstrip("\r\n").split("\t")

            if len(parts) < 3:
                malformed += 1
                continue

            if parts[0] != TAX_ID:
                continue

            rows += 1
            gene_id = parts[1]

            if gene_id not in ("", "-"):
                genes.add(gene_id)

            if kind in ("gene2accession", "gene2refseq"):
                if len(parts) > 3 and parts[3] != "-":
                    rna_accessions.add(parts[3])

                if len(parts) > 5 and parts[5] != "-":
                    protein_accessions.add(parts[5])

            elif kind == "gene2pubmed":
                if parts[2] != "-":
                    pmids.add(parts[2])

    return {
        "human_rows": rows,
        "unique_gene_ids": len(genes),
        "unique_rna_accessions": len(rna_accessions),
        "unique_protein_accessions": len(protein_accessions),
        "unique_pmids": len(pmids),
        "malformed_rows": malformed,
    }

def main():
    results = {
        "tax_id": TAX_ID,
        "source": "GENCODE v50 / GRCh38 and NCBI Gene",
        "files": {},
    }

    for name, path in FILES.items():
        print(f"\n[RUN] {name}: {path.name}")

        if not path.exists():
            results["files"][name] = {"error": "File not found"}
            print("[ERROR] File not found")
            continue

        try:
            if name == "rna_fasta":
                result = audit_fasta(path, "rna")
            elif name == "protein_fasta":
                result = audit_fasta(path, "protein")
            elif name in ("entrez", "refseq", "swissprot"):
                result = audit_gencode_mapping(path, name)
            elif name in ("gene2accession", "gene2refseq", "gene2pubmed"):
                result = audit_ncbi_table(path, name)
            else:
                result = {"note": "GTF audit is performed separately"}

            results["files"][name] = result
            print(json.dumps(result, ensure_ascii=False))

        except Exception as exc:
            results["files"][name] = {"error": repr(exc)}
            print("[ERROR]", repr(exc))

    output = OUT / "human_mapping_coverage.json"
    output.write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("[AUDIT COMPLETE]")
    print(f"[OUTPUT] {output}")

if __name__ == "__main__":
    main()
