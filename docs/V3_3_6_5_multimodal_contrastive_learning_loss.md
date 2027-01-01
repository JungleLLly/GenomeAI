# V3 Phase 3.6.5 — Multimodal Contrastive Learning Loss

## Purpose

Introduce a trainable, symmetric cross-modal InfoNCE objective over the
evidence-backed alignment groups emitted by Phase 3.6.4. Each modality keeps
its native encoder dimension; modality-specific projection heads map pooled
representations into a shared contrastive space.

## API

```python
from genome_models.contrastive import MultimodalContrastiveLoss

objective = MultimodalContrastiveLoss(
    {"dna": 256, "rna": 256, "protein": 512, "text": 768},
    projection_dim=256,
    temperature=0.07,
    learnable_temperature=True,
)
encoded = alignment_encoder(batch)
result = objective(encoded)
result.loss.backward()
```

## Objective

For each directed modality-pair group, L2-normalized projected pooled
embeddings form a cosine-similarity matrix. The diagonal entries are the
positive pairs in the exact order supplied by the alignment dataset; other
examples in that group are in-batch negatives. The objective averages
source-to-target and target-to-source cross entropy (symmetric InfoNCE).
Group losses are combined weighted by group batch size.

The temperature is represented in log space and clamped to configured
positive bounds. Projection heads and, by default, temperature are trainable.

## Data integrity and limitations

- This module consumes only pairings already established by the upstream
  evidence-backed alignment dataset; it does not infer or fabricate positives.
- Groups are independent: negatives are drawn only from the same directed
  modality-pair group, never across incompatible tokenizer or relation groups.
- A batch of one is mathematically finite but has no in-batch negatives and
  produces zero InfoNCE loss. Use at least two valid pairs per group for
  meaningful contrastive training.
- This initial objective uses diagonal one-to-one positives. The data pipeline
  must avoid duplicate biological records within a group or a later
  multi-positive objective should explicitly handle them.
- This phase does not add a training loop, checkpointing, distributed gather,
  hard-negative mining, or evaluation; those are outside Phase 3.6.5.

## Validation

```powershell
python -m compileall .\genome_models .\tests\test_multimodal_contrastive_loss.py
python -m unittest discover -s tests -p "test_multimodal_contrastive_loss.py" -v
python -m unittest discover -s tests -v
git status
```
