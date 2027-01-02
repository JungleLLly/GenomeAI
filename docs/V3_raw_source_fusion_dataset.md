# V3 — Raw-source fusion dataset construction

## Source policy

This pipeline builds training records only from the verified raw files under E:\GenomeAIData. It does not read data\processed\unified_filtered_v3 or any earlier processed dataset.

Required sources:
- GENCODE v50 GRCh38 primary assembly genome FASTA and GTF.
- GENCODE v50 protein-coding transcript and translation FASTA.
- GENCODE EntrezGene transcript-to-GeneID mapping.
- NCBI Gene gene2ensembl, gene_summary, and gene2pubmed, filtered to TaxID 9606.

## Biological pairing policy

- DNA records are reconstructed from the GRCh38 genomic exon coordinates in GTF, in transcript order and strand orientation.
- GENCODE v50 transcript FASTA is biologically transcript RNA but represents bases using A/C/G/T. The builder converts T to U before writing GenomeAI RNA records, whose canonical alphabet is A/C/G/U/N.
- A DNA/RNA pair is emitted only when the reconstructed exon sequence exactly matches the normalized transcript sequence after converting RNA U back to DNA T for comparison.
- RNA sequence length and SHA256 metadata are calculated from the normalized A/C/G/U/N sequence; raw source files are never modified.
- RNA/protein pairs require a shared transcript accession in the GENCODE protein FASTA header.
- Protein FASTA records containing the stop-symbol character `*` are excluded from `protein.jsonl`; their corresponding RNA-to-protein alignment examples are also omitted so no dangling protein references remain. The associated DNA, RNA, and text records and their valid alignment examples are retained. The manifest records the excluded protein and transcript IDs, GeneID, exclusion reason, and number of stop symbols.
- RNA/text pairs require an unambiguous NCBI GeneID mapping and a non-empty NCBI Gene summary.
- gene2pubmed PMIDs are stored as provenance metadata. They are not represented as abstracts. PubMed abstract acquisition is a separate data-ingestion step and must not be fabricated from PMID identifiers.

## Split and output

Splits are deterministic at NCBI GeneID level (80/10/10), so every transcript, protein, and text record associated with a GeneID remains in one split.

Output directory: E:\GenomeAIData\06_fusion_training

- dna.jsonl
- rna.jsonl
- protein.jsonl
- text.jsonl
- alignment.jsonl
- fusion_data_manifest.json
- _work\GRCh38.primary_assembly.genome.fa (decompressed reference cache)

The first run needs several GB of free disk space for the decompressed reference FASTA. Subsequent runs reuse that cache.

## Run

Smoke test (small, deterministic transcript subset):

    Set-Location D:\GenomeAI
    $env:PYTHONPATH = (Get-Location).Path
    python .\scripts\build_raw_fusion_dataset.py --max-transcripts 100 --output E:\GenomeAIData\06_fusion_training_smoke

Run the strict modality and alignment audits against the smoke output before considering a full rebuild:

    $DataRoot = "E:\GenomeAIData\06_fusion_training_smoke"
    $ReportRoot = "E:\GenomeAIData\07_audit_reports_smoke"
    New-Item -ItemType Directory -Force $ReportRoot | Out-Null
    python .\scripts\audit_multimodal_training_data.py --dna-records "$DataRoot\dna.jsonl" --rna-records "$DataRoot\rna.jsonl" --protein-records "$DataRoot\protein.jsonl" --text-records "$DataRoot\text.jsonl" --report "$ReportRoot\modality_audit.json" --strict
    python .\scripts\audit_multimodal_pretraining_readiness.py --alignment-jsonl "$DataRoot\alignment.jsonl" --dna-records "$DataRoot\dna.jsonl" --rna-records "$DataRoot\rna.jsonl" --protein-records "$DataRoot\protein.jsonl" --text-records "$DataRoot\text.jsonl" --report "$ReportRoot\alignment_readiness.json" --strict

Full build:

    python .\scripts\build_raw_fusion_dataset.py

Do not start training until the full build manifest and alignment integrity checks have been reviewed. The current text modality consists of NCBI Gene summaries; linked PubMed abstracts are not yet included.
