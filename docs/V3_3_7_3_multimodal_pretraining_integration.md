# V3 Phase 3.7.3 — Multimodal Pretraining Integration & Smoke Tests

## Scope

This phase adds an end-to-end CPU FP32 integration test for the Phase 3.7.2
run_multimodal_pretraining entry point. The fixture is synthetic and exists
only to validate software wiring; it is not biological training data and does
not measure model quality or GPU performance.

## Covered behavior

- Builds small, split-labelled JSONL record files and evidence-backed alignment
  pairs for DNA, RNA, protein, and text.
- Exercises the real AlignmentPairDataset, pair-aware DataLoaders, all four
  encoder adapters, the shared projection/contrastive objective, and trainer.
- Confirms train and validation datasets are isolated and test examples are
  not loaded by the training orchestrator.
- Runs one CPU FP32 optimizer step and the validation path.
- Verifies run configuration, metrics, and a checkpoint containing all four
  encoder states are written.
- Resumes from the saved epoch-boundary checkpoint and verifies the second
  epoch is completed and appended to the metrics log.

## Why CPU FP32

The test is deliberately tiny and deterministic enough for CI and local
development. It checks that the end-to-end software path executes; it is not a
substitute for a measured CUDA run on the target GPU, nor does it establish
throughput, memory headroom, convergence, or biological utility.

## Validation

~~~powershell
python -m compileall .\genome_training .\tests\test_multimodal_pretraining_integration.py
python -m unittest discover -s tests -p "test_multimodal_pretraining_integration.py" -v
python -m unittest discover -s tests -v
git status
~~~
