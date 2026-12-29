# GenomeGPT — V1 BioTextGPT starter

This repository is a research/education starter for a small biomedical-text GPT trained from scratch.
It deliberately separates V1 text modeling from V2 DNA sequence modeling.

## Scope

- V1: BioTextGPT, a decoder-only Transformer for biomedical text.
- NCBI acquisition: PubMed metadata/abstracts via NCBI E-utilities and reference assembly download via NCBI Datasets CLI.
- V2 preparation: preserve reference assembly FASTA/GFF3 files as raw inputs; do not feed raw DNA into the V1 text corpus.
- V3 is out of scope for this starter.

This is not a clinical model and must not be used for diagnosis, treatment, or individual genetic-risk decisions.

## 1. Environment (Windows 11)

Use a dedicated environment. Python 3.13 is the intended environment, but if a PyTorch/CUDA wheel or a dependency does not support your exact Python/CUDA combination, use Python 3.12 in a separate environment rather than forcing incompatible packages.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install a CUDA-enabled PyTorch build using the current official selector:
https://pytorch.org/get-started/locally/

Verify:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

If `torch.cuda.is_available()` is false, resolve the PyTorch/CUDA installation before training.

## 2. Project layout

```text
GenomeGPT/
  configs/
    biotextgpt.yaml
  data/
    raw/pubmed/
    processed/
    tokenized/
    evaluation/
  docs/
    01_System_Architecture.md
    02_Data_Source_Specification.md
    03_Model_Architecture.md
    04_Training_Strategy.md
  scripts/
    fetch_pubmed.py
    download_reference_genome.py
    prepare_corpus.py
    train_tokenizer.py
    train_biotextgpt.py
    generate.py
  src/genomegpt/
    __init__.py
    model.py
    data.py
    tokenizer_utils.py
  checkpoints/
  requirements.txt
```

## 3. Obtain PubMed abstracts

Start with a small query and a modest limit. NCBI E-utilities is used to retrieve PubMed records; the script writes one JSON object per line.

```powershell
python scripts/fetch_pubmed.py `
  --query '"genome"[Title/Abstract] AND "human"[Title/Abstract]' `
  --retmax 200 `
  --output data/raw/pubmed/pubmed_genome.jsonl
```

The script requests abstracts and metadata, not publisher full text. Respect NCBI usage policies, rate limits, database terms, copyright, and any applicable licenses. Use an NCBI API key only through an environment variable if you have one:

```powershell
$env:NCBI_API_KEY = "YOUR_KEY"
```

Do not commit API keys.

## 4. Prepare text and train a tokenizer

```powershell
python scripts/prepare_corpus.py `
  --input data/raw/pubmed/pubmed_genome.jsonl `
  --output data/processed/train.txt `
  --validation-output data/processed/validation.txt

python scripts/train_tokenizer.py `
  --input data/processed/pubmed_corpus.txt `
  --output-dir tokenizer
```

This creates a byte-level BPE tokenizer. Keep the tokenizer files with the model checkpoint; token IDs are only meaningful with the exact tokenizer that created them.

## 5. Train BioTextGPT

```powershell
python scripts/train_biotextgpt.py `
  --config configs/biotextgpt.yaml `
  --corpus data/processed/train.txt `
  --validation-corpus data/processed/validation.txt `
  --tokenizer tokenizer/tokenizer.json
```

For the first smoke test, use a few hundred abstracts and reduce `max_steps` to 20. Confirm the complete pipeline works before increasing the corpus or training duration.

To continue from the latest checkpoint in the configured checkpoint directory, pass `--resume` and increase `--max-steps` to the desired cumulative step count:

```powershell
python scripts/train_biotextgpt.py `
  --config configs/biotextgpt.yaml `
  --corpus data/processed/train.txt `
  --validation-corpus data/processed/validation.txt `
  --tokenizer tokenizer/tokenizer.json `
  --max-steps 10000 `
  --resume
```

Here, `10000` is the total target step, not 10,000 additional steps. `--resume CHECKPOINT` can select a specific checkpoint file. Resume restores model weights, AdamW state, mixed-precision scaler state, and random-number-generator state; it checks model/tokenizer compatibility. Keep the same model architecture and optimizer/batch settings, changing only the total `--max-steps` as needed. The saved learning-rate schedule is retained, reaching and then staying at its configured minimum if training continues beyond its original step limit.

Checkpoints created before resume support can also be loaded if the original tokenizer path is unchanged. Those older files did not store scaler or random-number-generator state, so those states start fresh.

## 6. Generate text

```powershell
python scripts/generate.py `
  --checkpoint checkpoints/biotextgpt.pt `
  --tokenizer tokenizer/tokenizer.json `
  --prompt "DNA replication is"
```

Generation is experimental and may produce false, fabricated, or scientifically misleading statements.

## 7. Download a reference assembly for V2

Install NCBI Datasets CLI following its official installation instructions:
https://www.ncbi.nlm.nih.gov/datasets/docs/v2/

Then:

```powershell
python scripts/download_reference_genome.py `
  --accession GCF_000001405.40 `
  --output data/raw/ncbi
```

The script invokes `datasets download genome accession ... --include genome,gff3,rna,protein`.
The human reference assembly is public reference data, not an individual's genome. Verify assembly version and package contents before downstream analysis.

## 8. Hardware notes for RTX 5060 Laptop GPU (8 GB)

- Start with micro-batch size 1 and gradient accumulation 8.
- Start with context length 512.
- The starter config is approximately 459M parameters with `d_model: 1920` and the default 100,000-token vocabulary. AdamW updates are offloaded to CPU to reduce VRAM use; this makes training slower and requires several GB of available system RAM.
- Mixed precision is selected automatically: BF16 if supported, otherwise FP16.
- Gradient checkpointing is included.
- Monitor actual peak VRAM. The 8 GB limit is not a guarantee that every batch/configuration will fit.
- Avoid running another large embedding/LLM model on the GPU during training.
- On Windows, begin with `num_workers: 0` for DataLoader stability.

## 9. Important data and scientific safeguards

- A publicly reachable URL does not automatically grant permission to scrape, train on, or redistribute its content.
- Keep source URL, retrieval date, database accession, version/release, license/terms, and access status with every record.
- PubMed abstracts are not equivalent to full-text articles and may have different reuse terms.
- Do not download or train on controlled-access human genomic data without the required approvals and authorization.
- Do not put identifiable human genetic data into this project.
- Keep evaluation papers and benchmark records separate from training data to reduce leakage.
- This prototype is for research and education, not clinical use.

## 10. Next milestones

1. Validate NCBI acquisition and provenance.
2. Inspect corpus quality and remove duplicates/boilerplate.
3. Verify tokenizer vocabulary and tokenization examples.
4. Run a 20-step smoke test.
5. Add validation split and perplexity tracking.
6. Build V2 DNA tokenizer/model as a separate sequence-learning pipeline.
