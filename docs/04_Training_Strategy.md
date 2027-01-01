# 04 — Training Strategy

## 1. Milestones

### M0: Environment validation
- Install CUDA-enabled PyTorch.
- Confirm GPU visibility.
- Run a small forward/backward test.
- Record driver, CUDA runtime, PyTorch version and GPU name.

### M1: Data acquisition
- Fetch a small PubMed abstract sample.
- Save JSONL with PMID, title, abstract, journal, date, DOI and source.
- Record query, retrieval time and script version.
- Check terms and reuse permissions.

### M2: Corpus preparation
- Remove empty/short abstracts.
- Normalize whitespace without destroying scientific symbols.
- Deduplicate by PMID and normalized text hash.
- Split by document before token packing.
- Keep a held-out evaluation set.

### M3: Tokenizer
- Train byte-level BPE.
- Inspect tokenization of gene symbols, Greek letters, punctuation, units and common biomedical terms.
- Save tokenizer with exact corpus manifest.

### M4: Smoke training
- Use a small subset.
- Set max_steps to 20.
- Confirm loss is finite and decreases plausibly.
- Save and reload a checkpoint.
- Generate a short sample.

### M5: Baseline training
- Increase corpus and training steps only after quality checks.
- Log training/validation loss and perplexity.
- Save periodic checkpoints.
- Stop if validation loss diverges or data quality issues appear.

### M6: Evaluation
- Perplexity on held-out documents.
- Domain-specific term completion tests.
- Evidence-grounded QA tests (with retrieval in a later stage).
- Hallucination and citation checks.
- Duplicate/leakage checks.

## 2. V1 initial hyperparameters

See `configs/biotextgpt.yaml`. They are starting values, not guaranteed optimal settings.

- learning rate: 3e-4
- AdamW betas: 0.9, 0.95
- weight decay: 0.1
- warmup: 100 steps
- gradient clipping: 1.0
- micro-batch: 1
- accumulation: 8
- context: 512
- formal text baseline: `d_model=512`, 6 Transformer layers, 8 attention heads, dropout 0.1, tied token/output embeddings. `vocab_size` is set from the loaded tokenizer, not assumed from a hard-coded value.
- Lightweight comparison profile: `configs/biotextgpt_256.yaml` uses `d_model=256` and writes to `checkpoints/text_256/`, separate from the formal 512 baseline.
- precision: auto (BF16 if supported, else FP16)
- AdamW steps temporarily move parameters, gradients, and optimizer state to CPU to fit the configured model on an 8 GB GPU; expect slower optimizer steps and substantial system RAM use.

For a very small dataset, overfitting can happen quickly. More steps are not automatically better.

## 3. V1 checkpoint contents

Each checkpoint should preserve:

- model state
- optimizer state
- step
- model configuration
- tokenizer file/version
- random seed
- corpus manifest/hash
- code revision
- PyTorch and CUDA versions

## 4. V2 DNA MLM training

The DNA training entry point is `scripts/train_dna_mlm.py`. It uses the defaults in `DNAConfig` and `DNATrainingConfig`; unlike V1, it does not currently accept a YAML configuration file. Its input files are separate JSONL datasets:

- training: `data/processed/dna/train.jsonl`
- validation: `data/processed/dna/validation.jsonl`

Each line needs a string `sequence` field. Build the files from permitted reference/sequence sources while retaining source, assembly, chromosome/contig, coordinates, strand and checksum metadata. The loader does not filter records using a `split` field; train/validation separation must already be represented by separate files and non-overlapping genomic regions.

The default model uses 6-mer tokens (`k=6`, `stride=1`), a vocabulary of 4,101 IDs, a maximum window of 1,024 tokens, `d_model=1024`, 6 encoder layers and 8 attention heads. The data pipeline applies span MLM masking to about 15% of valid k-mers, with mean span length 3 and an overlap guard for overlapping k-mers. The objective is bidirectional masked-token cross entropy, not V1's causal next-token objective.

Run the default 1,000 optimizer-step training:

```powershell
python scripts/train_dna_mlm.py `
  --device auto `
  --precision auto
```

The default micro-batch is 2 with gradient accumulation 8 (effective batch size 16). `--precision auto` selects BF16 when supported, otherwise FP16 on CUDA; CPU and `--precision fp32` use full precision. `--device` accepts `auto`, `cuda` or `cpu`. `--max-steps`, `--batch-size`, `--warmup-ratio` / `--warmup-steps`, `--eval-interval`, `--save-interval` and `--output-dir` can override run settings.

## 5. V2 RNA/transcript MLM training

The RNA sequence path downloads NCBI Nucleotide transcript FASTA by RefSeq/GenBank accession with `scripts/download_rna_transcripts.py`, then uses `scripts/prepare_rna.py` to normalize T to U, preserve transcript/gene identifiers and checksums, and assign each transcript deterministically to train, validation or test. Chunks from one transcript remain in one split to avoid transcript-level leakage. The resulting JSONL files live under `data/processed/rna/`.

Train the independent RNA k-mer MLM baseline with `scripts/train_rna_mlm.py`. It uses a four-base A/C/G/U vocabulary and the same bidirectional encoder/overlap-guard MLM approach as the DNA path. Checkpoints are written separately to `checkpoints/rna/`; do not load a DNA checkpoint as an RNA checkpoint without an explicit vocabulary/compatibility evaluation.

The trainer uses AdamW, linear warmup followed by cosine decay, gradient clipping and periodic validation. Loss is accumulated weighted by the number of unmasked target tokens; non-finite updates and batches with no target tokens are skipped. Validation is performed at the configured interval and at the final step.

## 6. V2 protein amino-acid MLM training

Use `scripts/download_ncbi_proteins.py` to fetch NCBI Protein FASTA by accession, or download an assembly package with the existing NCBI Datasets wrapper using `--include protein`. `scripts/prepare_protein.py` normalizes protein symbols, preserves accessions and sequence checksums, and assigns entire accessions to train/validation/test before chunking. By default, 1,024-residue chunks do not overlap and short proteins are retained.

Run `scripts/train_protein_mlm.py` to train the amino-acid character tokenizer + bidirectional Transformer encoder + MLM head. It uses the same AdamW, mixed-precision, warmup/cosine schedule, gradient clipping, periodic validation and latest/best checkpoint pattern as the RNA baseline. Checkpoints are isolated under `checkpoints/protein/`; do not mix protein checkpoints with DNA/RNA checkpoints.

Output defaults to `checkpoints/dna/`:

- `latest.pt`: resumable model, optimizer, scheduler, scaler (if enabled), RNG states, completed step, configs and best validation loss.
- `best.pt`: checkpoint with the lowest finite validation loss observed.
- `training_log.jsonl`: append-only train and validation metrics; resume preserves and appends to this log.

To resume from `latest.pt`, increase `--max-steps` to a cumulative target larger than the checkpoint's completed step:

```powershell
python scripts/train_dna_mlm.py `
  --max-steps 2000 `
  --resume
```

`--resume CHECKPOINT` loads a specific checkpoint. If resuming at the existing `max_steps` without increasing it, the trainer reports that the target has already been reached and exits without further updates. Preserve compatible model dimensions, tokenizer `k`/stride and data preprocessing between runs.

## 7. Evaluation rules

- Do not use training documents for validation.
- Group by PMID/publication to avoid abstract variants leaking across splits.
- Report dataset size and source composition.
- Report uncertainty and failure cases.
- Do not describe text fluency as biological correctness.
- For gene/variant claims, retrieve primary database records and preserve evidence links.

## 8. V2 and V3 gates

V2's initial MLM training path is implemented, but it is only a representation-learning baseline. Evaluate it on held-out genomic regions and defined downstream tasks before making claims about biological performance. V3 starts only when each modality has a validated data pipeline and baseline. Do not use a single aggregate score to hide weak modalities.

## 9. Intended use

Research and education only. No clinical diagnosis, treatment selection or individual genetic-risk prediction. Any future clinical application would require a separate regulatory, privacy, security and clinical-validation program.
