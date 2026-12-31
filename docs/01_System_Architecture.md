# 01 — GenomeGPT System Architecture

## 1. Mission

GenomeGPT is a staged research project for human biology and bioinformatics.
The roadmap is:

- V1: BioTextGPT — biomedical text language model.
- V2: DNA and RNA/transcript k-mer Transformer encoders trained with masked language modeling.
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

## 6. V2: DNA and RNA masked-language-model baselines

The repository includes separate DNA and RNA MLM implementations in `genome_models/dna/` and `genome_models/rna/`. RNA transcript FASTA can be acquired with `scripts/download_rna_transcripts.py`, normalized and split with `scripts/prepare_rna.py`, then trained with `scripts/train_rna_mlm.py`. Both modalities are independent of the V1 text tokenizer and model:

```text
separate train/validation JSONL
 -> 6-mer tokenizer (configurable k and stride)
 -> fixed-length token windows
 -> span masking with overlap guard
 -> bidirectional Transformer encoder
 -> masked-token cross entropy
 -> latest/best checkpoints + JSONL metrics
```

The DNA and RNA JSONL loaders index sequence records by file offset rather than retaining all sequences in RAM. The RNA preparation pipeline assigns entire transcripts to a single split before chunking, avoiding transcript-level train/validation/test leakage.

The current default is `k=6`, `stride=1`, vocabulary size `4**6 + 5 = 4101`, max sequence length 1024, hidden size 1024, 6 encoder layers and 8 attention heads. Evaluation is MLM loss on held-out regions; this baseline does not establish biological utility or support clinical use.

## 7. V3

V3 investigates cross-modal alignment and task heads. Multimodal fusion should only be attempted after each modality has an independently validated baseline.

## 8. Safety and intended use

The system is for education and research. It is not a medical device and must not provide personal diagnosis, treatment recommendations or individual genetic-risk conclusions. Controlled-access human data requires appropriate authorization and governance.
