# GenomeAI — biomedical text and sequence MLM starter

This repository is a research/education starter with separate training paths: V1 biomedical-text GPT and V2 DNA/RNA/protein masked-language-model baselines.

## Scope

- V1: BioTextGPT, a decoder-only Transformer for biomedical text.
- NCBI acquisition: PubMed metadata/abstracts via NCBI E-utilities and reference assembly download via NCBI Datasets CLI.
- V2: DNA and RNA k-mer encoders plus a protein amino-acid Transformer encoder, trained with masked language modeling from separate JSONL files.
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
GenomeAI/
  configs/
    biotextgpt.yaml
  data/
    raw/pubmed/
    processed/
      dna/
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
    train_dna_mlm.py
    generate.py
  genome_models/dna/
    config.py
    dataset.py
    model.py
  src/genomegpt/
    __init__.py
    model.py
    data.py
    tokenizer_utils.py
  checkpoints/
    dna/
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

## 7. Train the DNA MLM baseline (V2)

The DNA pipeline is separate from BioTextGPT. Prepare distinct training and validation JSONL files at the configured defaults:

- `data/processed/dna/train.jsonl`
- `data/processed/dna/validation.jsonl`

Each line is one JSON object with a DNA `sequence`. The other fields below are useful provenance fields; the current dataset loader reads `sequence` and does not split a shared file by its `split` field.

```json
{"chromosome":"chr22","start":1000,"end":1048,"sequence":"ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT","split":"train"}
```

Create DNA train and validation files from non-overlapping biological regions to avoid sequence leakage. A DNA-specific FASTA-to-JSONL preparation command is not currently included.

Run with the default 1,000 optimizer updates:

```powershell
python scripts/train_dna_mlm.py `
  --device auto `
  --precision auto
```

The command accepts `--device auto|cuda|cpu`, `--precision auto|bf16|fp16|fp32`, `--batch-size`, `--max-steps`, `--warmup-ratio` or `--warmup-steps`, `--eval-interval`, `--save-interval`, and `--output-dir`. Default paths and remaining hyperparameters are in `DNATrainingConfig` in `genome_models/dna/config.py`. The default model uses 6-base k-mers with stride 1, a 1,024-token window, 1,024 hidden dimensions, 6 encoder layers, and 8 attention heads.

Checkpoints and metrics are written under `checkpoints/dna/` by default:

- `latest.pt` is the latest resumable training state.
- `best.pt` is saved when validation loss improves.
- `training_log.jsonl` appends train/validation metrics.

To continue from the latest checkpoint, raise `--max-steps` to the desired cumulative optimizer-step target:

```powershell
python scripts/train_dna_mlm.py `
  --max-steps 2000 `
  --resume
```

Use `--resume CHECKPOINT` to select a checkpoint explicitly. Resume restores model, optimizer, scheduler, scaler (when enabled), RNG states, completed step, and best validation loss. Keep the model shape and tokenizer settings compatible with the checkpoint. `--max-steps` is a total target, not an additional-step count.

## 8. Prepare RNA/transcript sequences (V2)

Download NCBI transcript sequences from accession IDs or a text list:

```powershell
python scripts/download_rna_transcripts.py `
  --accession NM_000546.6 NR_000001.1 `
  --output data/raw/ncbi/rna/transcripts.fasta
```

Or use one accession per line:

```text
NM_000546.6
NR_000001.1
```

```powershell
python scripts/download_rna_transcripts.py `
  --accession-file data/raw/ncbi/rna/accessions.txt
```

Convert transcript FASTA into provenance-preserving JSONL:

```powershell
python scripts/prepare_rna.py `
  --input data/raw/ncbi/rna/transcripts.fasta `
  --output-dir data/processed/rna
```

The transcript identifier is used for deterministic train/validation/test assignment, reducing leakage between chunks of the same transcript. T in source FASTA is normalized to U; processed sequences contain A/C/G/U and N for ambiguous bases.

Train the RNA k-mer masked-language-model baseline:

```powershell
python scripts/train_rna_mlm.py `
  --device auto `
  --precision auto
```

Outputs follow the DNA training pattern under `checkpoints/rna/`: `latest.pt`, `best.pt`, and `training_log.jsonl`.

## 9. Prepare protein sequences and train Protein MLM (V2)

Download NCBI protein FASTA by accession list with E-utilities:

```powershell
python scripts/download_ncbi_proteins.py `
  --accession NP_000537.3 `
  --output data/raw/ncbi/protein/proteins.fasta
```

For a larger list, put one protein accession per line in a text file and pass `--accession-file`. The downloader writes a SHA-256 manifest alongside the FASTA. To download the annotated proteins associated with an assembly instead, use the NCBI Datasets route in the next section with `--include protein`.

Convert FASTA to train/validation/test JSONL. Splits are assigned by protein accession before chunking, so fragments from the same protein cannot cross splits:

```powershell
python scripts/prepare_protein.py `
  --input data/raw/ncbi/protein/proteins.fasta `
  --output-dir data/processed/protein `
  --chunk-size 1024
```

Train the character-level amino-acid MLM:

```powershell
python scripts/train_protein_mlm.py `
  --device auto `
  --precision auto
```

The tokenizer has 26 amino-acid symbols (20 canonical and B/Z/J/X/U/O) plus PAD, UNK, MASK, CLS and SEP IDs. MLM selects 15% of residue positions and applies the 80% MASK / 10% random residue / 10% unchanged corruption rule. Checkpoints and metrics are written to `checkpoints/protein/`.

## 10. Download a reference assembly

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

## 11. Hardware notes for RTX 5060 Laptop GPU (8 GB)

- Start with micro-batch size 1 and gradient accumulation 8.
- Start with context length 512.
- The formal text baseline uses `d_model: 512`, 6 layers, 8 attention heads, context length 512, and tied input/output embeddings. The actual vocabulary size is taken from the supplied tokenizer at runtime. The previous 1,920-dimensional configuration is not the default training baseline. AdamW updates are offloaded to CPU to reduce VRAM use; this makes training slower and requires additional system RAM.
- A lightweight comparison profile is available at `configs/biotextgpt_256.yaml` (`d_model: 256`). It writes checkpoints under `checkpoints/text_256/` to keep it separate from the formal baseline.
- Mixed precision is selected automatically: BF16 if supported, otherwise FP16.
- Gradient checkpointing is included.
- Monitor actual peak VRAM. The 8 GB limit is not a guarantee that every batch/configuration will fit.
- Avoid running another large embedding/LLM model on the GPU during training.
- On Windows, begin with `num_workers: 0` for DataLoader stability.
- The DNA model defaults to a larger 1,024-dimensional encoder than the previous 256-dimensional default. Profile it on the target GPU and lower the model configuration in code if it does not fit.

## 10. Important data and scientific safeguards

- A publicly reachable URL does not automatically grant permission to scrape, train on, or redistribute its content.
- Keep source URL, retrieval date, database accession, version/release, license/terms, and access status with every record.
- PubMed abstracts are not equivalent to full-text articles and may have different reuse terms.
- Do not download or train on controlled-access human genomic data without the required approvals and authorization.
- Do not put identifiable human genetic data into this project.
- Keep evaluation papers and benchmark records separate from training data to reduce leakage.
- Keep DNA train/validation regions separate; overlapping k-mer windows from the same genomic region must not cross splits.
- This prototype is for research and education, not clinical use.

## 11. Next milestones

1. Validate NCBI acquisition and provenance for both text and sequence inputs.
2. Inspect corpus quality and remove duplicates/boilerplate.
3. Verify DNA tokenization, masking, and split isolation on a small fixture.
4. Run short V1 and DNA MLM smoke tests.
5. Evaluate DNA representations on a defined downstream task before making biological-performance claims.
