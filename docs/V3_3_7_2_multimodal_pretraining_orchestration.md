# V3 Phase 3.7.2 — Multimodal Pretraining Orchestration

## Scope

This phase connects the existing evidence-backed alignment dataset, modality
adapters, symmetric contrastive objective, and alignment trainer into one
reproducible run function. It does not invent biological pairs and does not
silently create model/tokenizer instances.

## API

Construct the four modality-specific encoder adapters and tokenizers using
the exact model checkpoints and tokenizer assets selected for the experiment.
Then call `run_multimodal_pretraining` with a `MultimodalPretrainingConfig`.
The caller retains ownership of model/tokenizer loading because the repository
does not yet define one canonical pretrained checkpoint format for all four
modalities.

The orchestrator:
- loads only the requested train and validation splits from the evidence-backed
  alignment JSONL;
- uses modality-pair-aware batches for both training and validation, avoiding
  singleton groups with no in-batch negatives;
- shuffles training deterministically by seed and epoch; validation remains
  ordered and deterministic;
- constructs the shared projection/contrastive objective and trainer;
- writes `run_config.json`, `metrics.jsonl`, and atomic `latest.pt` checkpoints;
- supports resume through the trainer's existing epoch-boundary semantics.

Validation pair groups containing only one example are rejected. Test data is
not loaded or used by this run function. Use the Phase 3.6.7 full-split retrieval
evaluator once model selection is complete.

## 8 GB VRAM starting point

Defaults are deliberately conservative:
- training batch size 2 per directed modality-pair group;
- validation batch size 8 per directed modality-pair group;
- gradient accumulation 8;
- max sequence length 512 per modality (override from measured memory budget);
- automatic precision (BF16 when CUDA supports it, otherwise FP16 on CUDA);
- zero DataLoader workers for predictable Windows behavior.

Gradient accumulation does not reduce the activation memory of an individual
batch. If CUDA OOM occurs, reduce sequence lengths first, then per-step
training batch size cannot go below 2 for in-batch InfoNCE; consider freezing
selected encoder layers in a separately validated experiment rather than
silently changing trainability.

The default config records requested settings, not measured GPU throughput.
The caller must ensure configured `input_dims` match the actual encoder
pooled hidden dimensions and that tokenizer vocabularies match their models.

## Example

```python
from genome_training.pretraining import (
    MultimodalPretrainingConfig,
    run_multimodal_pretraining,
)

config = MultimodalPretrainingConfig(
    alignment_jsonl="data/alignment/alignment_pairs.jsonl",
    record_paths={
        "dna": "data/records/dna.jsonl",
        "rna": "data/records/rna.jsonl",
        "protein": "data/records/protein.jsonl",
        "text": "data/records/text.jsonl",
    },
    max_lengths={"dna": 512, "rna": 512, "protein": 512, "text": 512},
    input_dims={"dna": 256, "rna": 256, "protein": 256, "text": 256},
    output_dir="checkpoints/multimodal_v3",
)
run = run_multimodal_pretraining(
    config, encoders=encoder_adapters, tokenizers=tokenizers,
)
```

## Validation

```powershell
python -m compileall .\genome_training .\tests\test_multimodal_pretraining_orchestration.py
python -m unittest discover -s tests -p "test_multimodal_pretraining_orchestration.py" -v
python -m unittest discover -s tests -v
git status
```
