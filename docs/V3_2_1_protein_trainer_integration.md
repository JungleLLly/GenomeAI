# GenomeAI V3 Phase 2.1 — Protein MLM trainer integration

## Scope

This phase migrates only `scripts/train_protein_mlm.py` to the shared
`genome_training` infrastructure. DNA, RNA, and BioTextGPT trainers are
intentionally unchanged.

## Changes

- New Protein MLM checkpoints are written with
  `CheckpointManager` (format `genomeai.training_checkpoint`, schema v1).
- `TrainingState` records the protein modality, optimizer step, epoch,
  best validation loss, and skipped AMP optimizer updates.
- Training and validation metrics are emitted through
  `TrainingEventLogger` using the shared JSONL event envelope.
- Existing output filenames (`latest.pt`, `best.pt`, and
  `training_log.jsonl`) are preserved.
- The trainer detects and loads legacy
  `protein_amino_acid_mlm` checkpoints, so existing Protein runs remain
  resumable. New saves use the unified format.

## Compatibility and resume semantics

- The model architecture, tokenizer, dataset, optimizer, scheduler, precision
  selection, gradient accumulation, and CLI defaults remain unchanged.
- Unified resume validates the model configuration fingerprint and restores
  optimizer, scheduler, scaler, and RNG state.
- Legacy checkpoint loading is explicit and model-specific. It is not a
  generic conversion utility.
- Exact mid-epoch replay is not guaranteed: the current DataLoader sampler
  position and dataset iterator state are not persisted. A resumed run starts
  a fresh iterator at the recorded epoch. Sampler/dataset replay will require
  a separate design and tests.
- Only load trusted local checkpoint files. PyTorch checkpoint deserialization
  uses pickle-backed serialization.

## Validation

Run on Windows PowerShell from the repository root:

```powershell
python -m unittest discover -s tests -p "test_train_protein_mlm.py" -v
python -m unittest discover -s tests -p "test_unified_training_infrastructure.py" -v
python -m unittest discover -s tests -v
```

The Protein smoke test covers one-step training, unified checkpoint metadata,
event-log structure, and resume from a unified checkpoint. A separate fixture
test verifies loading a legacy Protein checkpoint.
