# 02 — Data Source Specification

## 1. Source inventory

| Source | Candidate resources | Primary role | Preferred access |
|---|---|---|---|
| NHGRI / genome.gov | educational genomics resources, research pages | human genomics concepts | permitted web/API/download |
| NIH | institutes, research resources, repositories | biomedical context | resource-specific APIs |
| NCBI | PubMed, Gene, Datasets, RefSeq, GEO, ClinVar | literature, genes, sequences, variation | E-utilities, Datasets, FTP/API |
| Ensembl | genes, transcripts, variation, comparative genomics | genome annotation | REST API, FTP |
| EMBL-EBI | ENA, UniProt, Europe PMC, Expression Atlas | nucleotide/protein/literature/expression | service APIs and downloads |
| Human Protein Atlas | tissue/cell protein expression and localization | protein and tissue evidence | official downloads/API |
| UCSC | genome assemblies, annotation tracks, conservation | coordinate-based annotation | Table Browser, API, downloads |
| CNCB-NGDC | GWH, GSA, BioProject, BioSample | genomics and omics data | official APIs/downloads |

This is a source map, not a claim that every record is open for unrestricted reuse. Check the specific dataset's terms and license.

## 2. V1 priority

Start with a narrow, auditable text corpus:

1. PubMed metadata and abstracts retrieved through NCBI E-utilities.
2. Public educational material with terms that permit the planned use.
3. Open-access full text only when the article license explicitly permits the intended text/data mining and model-training use.
4. Original explanations and synthetic teaching examples authored for this project.

The starter fetcher retrieves PubMed abstracts/metadata only. It does not bypass publisher access controls or fetch paywalled full text.

## 3. NCBI E-utilities

The starter script uses:

- `esearch.fcgi` to find PubMed IDs.
- `efetch.fcgi` to retrieve XML records.
- XML parsing to extract title, abstract, PMID, DOI (when available), publication date and journal.

Use a conservative request rate. NCBI's current policies should be checked before large jobs. Provide a contact email and API key where appropriate. Keep the API key in an environment variable; never commit it.

Example:

```powershell
python scripts/fetch_pubmed.py `
  --query '"human genome"[Title/Abstract]' `
  --retmax 100 `
  --output data/raw/pubmed/human_genome.jsonl
```

## 4. NCBI Datasets reference assembly

The starter downloader wraps the NCBI Datasets CLI:

```powershell
python scripts/download_reference_genome.py `
  --accession GCF_000001405.40 `
  --output data/raw/ncbi
```

The accession is a specific assembly record. Verify the current assembly metadata, selected files and checksums. Store the downloaded ZIP and extracted contents separately.

## 5. Structured data formats

| Format | Typical content | Handling |
|---|---|---|
| FASTA | DNA/RNA/protein sequences | Biopython; preserve headers |
| GFF3 / GTF | genomic feature annotations | coordinate-aware parser |
| VCF | variants | variant-aware parser; strict access governance |
| TSV / CSV | expression and metadata | schema validation |
| JSON / XML | API records | schema-aware parsing |
| BigWig / BigBed | genome tracks | interval/track tools |

## 6. DNA MLM JSONL input

The DNA training entry point reads JSONL sequence files, separate from the V1 biomedical-text corpus. The default paths are:

- `data/processed/dna/train.jsonl`
- `data/processed/dna/validation.jsonl`

Each non-empty line must be a JSON object with a string `sequence` field. The loader accepts additional provenance fields, for example:

```json
{"chromosome":"chr22","start":1000,"end":1048,"sequence":"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT","split":"train"}
```

The current loader uses `sequence` and does not filter records using `split`; create physically separate train and validation files. Split by chromosome or non-overlapping genomic regions before windowing, and keep assembly, coordinates, strand, and source metadata with the records. Do not put adjacent/overlapping regions from the same locus in different splits.

The loader builds a byte-offset index and reads sequence records on demand, so DNA strings are not all retained in RAM. Each record is tokenized into k-mers and divided into windows up to `max_length` tokens (default 1024). Windows shorter than `min_window_tokens` (default 32) are skipped, including a short trailing remainder. Ambiguous bases produce the `UNK` token and are excluded from MLM target positions.

The training code does not currently provide FASTA-to-JSONL conversion. Preserve original FASTA files and checksums, and generate the processed JSONL with a provenance-aware preprocessing step before training.

## 7. Protein MLM FASTA and JSONL

Protein sequences can be downloaded from NCBI Protein by accession with `scripts/download_ncbi_proteins.py`, or included in an NCBI Datasets assembly package with `--include protein`. Keep the original FASTA and the downloader's manifest/checksum under the raw-data directory.

Run `scripts/prepare_protein.py` to create separate `train.jsonl`, `validation.jsonl` and `test.jsonl` files. Each JSONL record contains `protein_id`, optional gene/protein annotations, source FASTA header, chunk coordinates, split, normalized `sequence` and SHA-256. Invalid symbols map to X, and chunks from a protein accession are kept in a single deterministic split.

The protein tokenizer emits one token per amino acid. Its 26 symbols are the canonical 20 residues plus B/Z/J/X/U/O; sequences containing only invalid symbols should be reviewed before training even though preparation normalizes them.

## 8. Canonical identity and assembly

Maintain explicit identifiers:

- NCBI GeneID
- Ensembl Gene ID / Transcript ID
- RefSeq accession
- UniProt accession
- NCBI Taxonomy ID
- dbSNP rsID / ClinVar Variation ID, where appropriate

Do not assume that symbols are unique or stable. Preserve synonyms separately.

For genomic coordinates, store assembly (for example, GRCh38), chromosome/contig accession, coordinate convention (0-based half-open or 1-based closed), strand and annotation release. Do not mix GRCh37 and GRCh38 coordinates without an explicit liftover process and validation.

## 9. Data quality

- Deduplicate by stable accession and content checksum.
- Keep source-specific raw data immutable.
- Record failed and partial downloads.
- Validate sequence alphabet and lengths.
- Check annotation coordinates against contig lengths.
- Keep train/validation/test splits grouped by source record or publication to reduce leakage.
- Preserve retraction/correction status for literature when available.

## 10. Privacy, access and licensing

Use reference genomes and public datasets with appropriate reuse terms for the initial project. Do not download or process controlled-access human genomic data without authorization. A public portal does not imply every dataset is unrestricted. Do not place identifiable human genetic data in the training corpus.
