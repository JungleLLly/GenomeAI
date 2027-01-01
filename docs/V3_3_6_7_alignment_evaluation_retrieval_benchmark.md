# V3 Phase 3.6.7 — Alignment Evaluation and Retrieval Benchmark

## Purpose

Add an independent, exact retrieval benchmark for a held-out alignment split.
The evaluator pools embeddings across **all batches** for each directed
modality-pair group before ranking. This is intentionally different from the
training loop's per-minibatch Recall@K diagnostics.

## API

After restoring the selected model and projection-head checkpoint into a
`MultimodalAlignmentTrainer`, create an unshuffled DataLoader backed by
`AlignmentPairDataset(split="test")` and evaluate it:

```python
from genome_training.alignment_evaluation import (
    AlignmentEvaluationConfig,
    AlignmentRetrievalEvaluator,
)

evaluator = AlignmentRetrievalEvaluator(
    trainer,
    config=AlignmentEvaluationConfig(ks=(1, 5, 10)),
)
results = evaluator.evaluate(test_loader)
print(results["overall"])
```

The evaluator uses the trainer's encoder, objective, device, and precision
configuration. It does not create an optimizer step or modify model weights.
It restores the modules' previous train/eval modes after evaluation.

## Metrics

- Bidirectional Recall@K: source-to-target and target-to-source queries are
  pooled together; K is capped naturally by the number of candidates.
- Mean reciprocal rank (MRR), mean rank, and median rank.
- Mean positive cosine similarity.
- Per-directed-modality-pair results plus micro (query-weighted) and macro
  (equal group-weighted) aggregates.

## Benchmark protocol and safeguards

- The default expected split is strictly `test`; validation/train rows are
  rejected rather than silently included.
- Each example must retain example ID, source/target record IDs, relation ID,
  relation type, split, and non-empty evidence provenance.
- Duplicate example IDs and duplicate source or target record IDs within a
  directed modality group are rejected. This benchmark assumes one-to-one
  positives. Multi-positive biology requires a separately specified metric
  and relevance mapping; records are never silently deduplicated.
- Candidate pools span the complete selected split within each directed
  modality-pair group, not just the current minibatch.
- Exact similarity ranking is quadratic in candidate count. The default
  per-group cap is 5,000; increasing it is an explicit memory/time decision.
- No new positives, negatives, entity matches, or biological relationships
  are inferred. All rows must originate from the existing evidence-backed,
  split-safe alignment dataset.
- This is a retrieval benchmark, not proof of biological validity or
  generalization beyond the curated test set.

## Windows PowerShell validation

```powershell
python -m compileall .\genome_training .\tests\test_multimodal_alignment_evaluation.py
python -m unittest discover -s tests -p "test_multimodal_alignment_evaluation.py" -v
python -m unittest discover -s tests -v
git status
```
