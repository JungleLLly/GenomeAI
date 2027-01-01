# GenomeAI V3 Phase 2.2 — DNA MLM trainer integration

## Scope

This change migrates only `scripts/train_dna_mlm.py` to the shared
`genome_training` infrastructure. Protein was migrated in Phase 2.1.
RNA and BioTextGPT trainers remain unchanged.

## Changes

- New DNA checkpoints use `CheckpointManager` with the versioned unified
  checkpoint envelope and DNA modality metadata.
- `TrainingState` tracks optimizer step, epoch, best validation loss, and
  skipped AMP updates.
- Training, validation, non-finite-loss, and skipped-optimizer events use
  `TrainingEventLogger`.
- Existing output names `latest.pt`, `best.pt`, and
  `training_log.jsonl` are preserved.
- The loader supports both the unified checkpoint format and the previous
  DNA checkpoint format (`step`, `best_val_loss`, model/optimizer/scheduler
  state dictionaries and RNG states).
- CLI accepts optional `--train-path` and `--validation-path` overrides
  while preserving existing defaults.

## Compatibility

- DNA model, tokenizer, masking dataset, optimizer, warmup/cosine scheduler,
  precision selection, gradient accumulation, and default paths remain
  unchanged.
- Legacy checkpoint loading is explicit and DNA-specific.
- Only load trusted local checkpoint files; PyTorch checkpoint deserialization
  uses pickle-backed serialization.
- The DataLoader sampler position and partial gradient-accumulation state are
  not stored. Resume restarts a fresh iterator at the saved epoch and is not
  guaranteed to reproduce the exact next batch after an interrupted epoch.

## Validation

Run from the repository root in Windows PowerShell:

```powershell
python -m unittest discover -s tests -p "test_train_dna_mlm.py" -v
python -m unittest discover -s tests -p "test_unified_training_infrastructure.py" -v
python -m unittest discover -s tests -p "test_dna_*.py" -v
python -m unittest discover -s tests -v
```

The new DNA trainer tests cover a one-step CPU smoke run, unified checkpoint
metadata, event-log envelope, resume from the unified checkpoint, and loading
of a legacy DNA checkpoint.
