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

## 2. Initial hyperparameters

See `configs/biotextgpt.yaml`. They are starting values, not guaranteed optimal settings.

- learning rate: 3e-4
- AdamW betas: 0.9, 0.95
- weight decay: 0.1
- warmup: 100 steps
- gradient clipping: 1.0
- micro-batch: 1
- accumulation: 8
- context: 512
- precision: auto (BF16 if supported, else FP16)
- AdamW steps temporarily move parameters, gradients, and optimizer state to CPU to fit the configured model on an 8 GB GPU; expect slower optimizer steps and substantial system RAM use.

For a very small dataset, overfitting can happen quickly. More steps are not automatically better.

## 3. Checkpoint contents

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

## 4. Evaluation rules

- Do not use training documents for validation.
- Group by PMID/publication to avoid abstract variants leaking across splits.
- Report dataset size and source composition.
- Report uncertainty and failure cases.
- Do not describe text fluency as biological correctness.
- For gene/variant claims, retrieve primary database records and preserve evidence links.

## 5. V2 and V3 gates

V2 starts when V1's data and training pipeline is reproducible. V3 starts only when each modality has a validated data pipeline and baseline. Do not use a single aggregate score to hide weak modalities.

## 6. Intended use

Research and education only. No clinical diagnosis, treatment selection or individual genetic-risk prediction. Any future clinical application would require a separate regulatory, privacy, security and clinical-validation program.
