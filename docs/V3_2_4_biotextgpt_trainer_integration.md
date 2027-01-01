# V3 Phase 2.4 — BioTextGPT Trainer Integration

## Scope

This phase migrates the existing BioTextGPT text trainer to the shared
`genome_training` infrastructure. The BioTextGPT model, tokenizer, token-block
dataset, corpus preprocessing, optimizer, gradient accumulation, AMP selection,
and learning-rate calculation are intentionally left unchanged.

## Unified checkpoint

The trainer now writes versioned text-modality checkpoints through
`CheckpointManager`. The existing `biotextgpt.pt` output filename is retained
for compatibility with the current workflow, and `latest.pt` / `best.pt`
are also maintained in the configured checkpoint directory.

Checkpoint metadata includes the text training state, model/training
configuration, tokenizer path and SHA-256, schedule length, and RNG state.
Resume validates the model configuration and tokenizer identity before
continuing.

## Legacy compatibility

The loader accepts the previous BioTextGPT training dictionary format
(`step`, `model`, `optimizer`, `model_config`, tokenizer metadata, and
optional scaler/RNG state). Legacy checkpoints without a tokenizer hash must
be resumed with the exact tokenizer file path recorded by the old checkpoint.

Only trusted local PyTorch checkpoint files should be loaded.

## Events

Training, validation, best-checkpoint, periodic-checkpoint, and completion
events are appended to `training_log.jsonl` using
`TrainingEventLogger`. Existing text trainer stdout messages remain available.

## Resume limitations

As in the existing trainer, DataLoader sampler position and partially
accumulated gradients are not persisted. Resume restores the saved model,
optimizer, scaler, RNG, and global step, but does not promise bit-for-bit
replay from the exact middle of a gradient-accumulation window.

## Validation

Run:

```powershell
python -m compileall .\\scripts\\train_biotextgpt.py .\\tests\\test_train_biotextgpt.py
python -m unittest discover -s tests -p "test_train_biotextgpt.py" -v
python -m unittest discover -s tests -p "test_unified_training_infrastructure.py" -v
python -m unittest discover -s tests -v
```
