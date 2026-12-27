# 01 — GenomeGPT System Architecture

## 1. Mission

GenomeGPT is a staged research project for human biology and bioinformatics.
The roadmap is:

- V1: BioTextGPT — biomedical text language model.
- V2: DNA-GPT — nucleotide sequence representation/modeling.
- V3: multimodal integration of text, DNA, RNA, protein, expression and biological relations.

The stages are intentionally separated. V1 does not treat FASTA/GFF3/VCF files as ordinary prose.

## 2. High-level architecture

```text
Data Sources
  ├── NHGRI / genome.gov
  ├── NIH resources
  ├── NCBI (PubMed, Gene, Datasets, RefSeq, GEO, ClinVar)
  ├── Ensembl
  ├── EMBL-EBI (ENA, UniProt, Expression Atlas, Europe PMC)
  ├── Human Protein Atlas
  ├── UCSC Genome Browser
  └── CNCB-NGDC
          |
          v
Acquisition + provenance + access-control checks
          |
          v
Raw immutable snapshots
          |
          +---------------------------+
          |                           |
          v                           v
Biomedical text ETL             Structured biology ETL
          |                      FASTA / GFF3 / GTF /
          v                      VCF / TSV / matrices
Clean documents                       |
          |                           v
          v                      V2 sequence/annotation
BPE tokenizer                         pipelines
          |
          v
BioTextGPT (V1)
  ├── token embeddings
  ├── causal self-attention blocks
  ├── feed-forward blocks
  └── language-model head
          |
          v
Pretraining / evaluation / generation
          |
          v
Later: RAG + knowledge graph + multimodal fusion
```

## 3. Data planes

### Text plane (V1)

Biomedical explanations, abstracts, documentation and research summaries that are legally usable for the intended purpose. Every document carries provenance and licensing metadata.

### Sequence plane (V2)

Reference DNA/RNA/protein sequences and their annotations. Preserve the original FASTA/GFF3/GTF files, checksums, assembly accession, release, coordinate convention and source.

### Structured evidence plane

Gene, transcript, protein, variant, tissue, cell type and expression records. Use stable identifiers and explicit cross-reference tables. Never join records solely because display names look similar.

## 4. Provenance contract

Each acquired record should retain, where available:

- source database and source record/accession
- source URL or API endpoint
- retrieval timestamp (UTC)
- database release/version
- organism and taxonomy identifier
- genome assembly and coordinate system (when relevant)
- license/terms and access status
- checksum for downloaded files
- processing pipeline version

## 5. V1 architecture

V1 is a small decoder-only Transformer trained with causal next-token prediction. It is a learning/research baseline, not a clinically validated biomedical model.

V1 data flow:

```text
Permitted biomedical text
 -> normalization and filtering
 -> document-level train/validation split
 -> byte-level BPE tokenizer
 -> packed token blocks
 -> GPT causal language modeling
 -> checkpoint + tokenizer + evaluation report
```

Do not include raw genomic sequence files in the V1 text corpus. Keep abstracts and sequence records in separate pipelines.

## 6. V2 and V3

V2 adds a separate DNA sequence model and sequence-specific objectives. V3 investigates cross-modal alignment and task heads. Multimodal fusion should only be attempted after each modality has an independently validated baseline.

## 7. Safety and intended use

The system is for education and research. It is not a medical device and must not provide personal diagnosis, treatment recommendations or individual genetic-risk conclusions. Controlled-access human data requires appropriate authorization and governance.
