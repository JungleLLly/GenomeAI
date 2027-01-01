# V3 Phase 3.6.6 — Multimodal Alignment Training Loop

## Purpose

Jointly optimize the modality encoder modules and the projection/temperature
parameters in `MultimodalContrastiveLoss`, consuming only the directed
positive pairs supplied by the existing evidence-backed, split-safe
`AlignmentPairDataset`. No biological identity or pair is inferred here.

## API

Construct the existing modality adapters and
`MultimodalAlignmentEncoder`, then create
`MultimodalContrastiveLoss(input_dims, projection_dim=128)`. Pass both to
`MultimodalAlignmentTrainer`. Build train and validation DataLoaders with
the Phase 3.6.3 `AlignmentPairDataset` and `create_alignment_dataloader`.
The caller owns model/tokenizer/checkpoint construction; this phase does not
assume one canonical biomedical text tokenizer or pretrained model format.

```python
from genome_training.multimodal_alignment import (
    AlignmentTrainingConfig, MultimodalAlignmentTrainer,
)

trainer = MultimodalAlignmentTrainer(
    alignment_encoder, contrastive_objective,
    config=AlignmentTrainingConfig(
        learning_rate=2e-5,
        grad_accumulation_steps=8,
        warmup_steps=100,
        precision="auto",
        device="auto",
    ),
)
history = trainer.fit(
    train_loader, validation_loader,
    epochs=3,
    checkpoint_dir="checkpoints/v3_alignment",
    save_every_steps=100,
    max_steps=1000,  # optional smoke run
)
```

## Behavior and safeguards

- AdamW covers all trainable encoder, projection, and temperature parameters.
- Warmup plus cosine schedule by default; linear and constant schedules are available.
- Gradient accumulation, global norm clipping, CUDA bf16/fp16 autocast and fp16 scaler.
- Singleton directed groups are excluded because one pair provides no in-batch negatives.
- Validation reports loss, bidirectional retrieval Recall@1/Recall@5, and mean positive cosine similarity.
- Atomic checkpoints include all encoder/objective, optimizer, scheduler, scaler,
  RNG, config, global step and next epoch state. Only load trusted local checkpoint files.
- Epoch metrics append to `metrics.jsonl`.

Periodic checkpoints saved mid-epoch resume from the next epoch boundary.
The current DataLoader contract does not persist sampler permutation/cursor
state, so the remainder of the interrupted shuffled epoch is not replayed.
Epoch-end checkpoints provide the clearest resume boundary.

## 8 GB GPU starting point

Start with DataLoader batch size 2–4, sequence lengths sized per modality,
gradient accumulation 8–16, and `precision="auto"` (bf16 when supported).
Accumulation increases effective batch size but does not reduce per-batch
activation memory. Each directed group needs at least two examples for
non-degenerate in-batch InfoNCE.

## Windows PowerShell validation

```powershell
python -m compileall .\genome_training .\tests\test_multimodal_alignment_training.py
python -m unittest discover -s tests -p "test_multimodal_alignment_training.py" -v
python -m unittest discover -s tests -v
git status
```
