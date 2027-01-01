# V3 Phase 2.3 — RNA MLM Trainer Integration

## Scope

This phase migrates only `scripts/train_rna_mlm.py` to the shared GenomeAI V3 training infrastructure.

## Changes

- New checkpoints use `CheckpointManager` and the versioned unified format with modality `rna`.
- Training progress and best validation loss are tracked by `TrainingState`.
- Train, validation, non-finite-loss, and skipped AMP-update events use `TrainingEventLogger`.
- Existing output names remain `latest.pt`, `best.pt`, and `training_log.jsonl`.
- A legacy RNA checkpoint loader preserves resume support for the prior `rna_transcript_mlm` checkpoint format.
- Adds CPU smoke/resume and legacy-checkpoint compatibility tests.

## Compatibility

The RNA Transformer, k-mer tokenizer, masked dataset, optimizer family, scheduler family, precision choices, gradient accumulation, and default data/output paths remain unchanged. DNA and Protein trainers are not modified by this phase. BioTextGPT is out of scope.

## Resume limitation

The DataLoader sampler position and partial gradient-accumulation state are not persisted. Resume restores the saved epoch and RNG state but starts a fresh DataLoader iterator; exact mid-epoch replay is therefore not guaranteed.

## Validation

Run from the repository root on Windows PowerShell:

```powershell
python -m unittest discover -s tests -p "test_train_rna_mlm.py" -v
python -m unittest discover -s tests -p "test_rna_*.py" -v
python -m unittest discover -s tests -p "test_unified_training_infrastructure.py" -v
python -m unittest discover -s tests -v
```

This PR remains a draft until local Windows/PyTorch validation is reported.
