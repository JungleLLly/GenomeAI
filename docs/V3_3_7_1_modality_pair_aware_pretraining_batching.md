# V3 Phase 3.7.1 — Modality-Pair-Aware Pretraining Batching

## Purpose

Provide an opt-in DataLoader mode that groups evidence-backed alignment
examples by directed modality pair before batching. This prevents unrelated
modality groups from fragmenting a batch into singleton groups that the
symmetric in-batch InfoNCE objective cannot train.

## API

```python
from genome_data import AlignmentPairDataset, create_alignment_dataloader

train_dataset = AlignmentPairDataset(
    "alignment.jsonl",
    record_paths=record_paths,
    tokenizers=tokenizers,
    split="train",
    max_lengths={"dna": 512, "rna": 512, "protein": 512, "text": 512},
)
train_loader = create_alignment_dataloader(
    train_dataset,
    batch_size=2,  # must be >= 2
    shuffle=True,
    seed=42,
    num_workers=0,  # conservative Windows starting point
    pin_memory=True,
    group_by_modality_pair=True,
    singleton_policy="error",
)
```

For each training epoch, `MultimodalAlignmentTrainer.fit` calls
`set_epoch(epoch)` on a compatible batch sampler. Shuffling is deterministic
for a given seed and epoch.

## Batch and singleton policy

- Every emitted batch contains one directed pair key, e.g. `dna_to_protein`.
- Each batch contains at least two examples. A final one-example tail is
  merged into the previous batch, which can therefore have batch_size + 1.
- A modality-pair group containing exactly one example is rejected by default.
  `singleton_policy="drop"` explicitly excludes those groups; their keys and
  indices remain inspectable through `sampler.singleton_groups`.
- If every group is a singleton, construction fails even with drop enabled.
- No records, positives, negatives, relations, or evidence are generated.
  Example-to-metadata associations and all evidence fields are preserved; shuffled order is controlled by seed and epoch.

## Compatibility

The default `group_by_modality_pair=False` retains the previous general-purpose
DataLoader behavior. Use pair-aware mode for in-batch contrastive pretraining.
Validation and test loaders should normally remain unshuffled and should not
use the training sampler; the full-split evaluator consumes the complete test
split independently.

## 8 GB GPU starting point

Begin with per-modality max lengths around 512 and batch_size 2, then measure
peak VRAM before increasing either. Gradient accumulation increases effective
optimizer batch size but does not reduce activation memory for one batch.
Use BF16 only when the selected CUDA device reports support; otherwise the
existing trainer's automatic precision selection falls back to FP16 on CUDA.

## Windows PowerShell validation

```powershell
python -m compileall .\genome_data .\genome_training .\tests\test_alignment_pair_batch_sampler.py
python -m unittest discover -s tests -p "test_alignment_pair_batch_sampler.py" -v
python -m unittest discover -s tests -p "test_alignment_pair_dataset.py" -v
python -m unittest discover -s tests -p "test_multimodal_alignment_training.py" -v
python -m unittest discover -s tests -v
git status
```
