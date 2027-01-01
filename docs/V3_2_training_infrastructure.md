# GenomeAI V3 Phase 2 — unified training infrastructure

## Goal

Provide a common, versioned training-state/checkpoint/logging layer while
leaving V1/V2 model classes, tokenizers, training entry points, existing
checkpoint files, and prepared datasets untouched.

This phase establishes shared primitives. It does not yet rewrite the four
legacy training loops to call them; trainer-by-trainer adoption is a later,
separately tested migration.

## Modules

- `genome_training.state.TrainingState`: modality, optimizer-step count,
  epoch/micro-step progress, best metric, run identifier, and skipped updates.
- `genome_training.checkpoint.CheckpointManager`: atomic save, schema version,
  modality guard, model-config fingerprint, model/optimizer/scheduler/scaler
  states, and Python/NumPy/PyTorch CPU/CUDA RNG state.
- `genome_training.logging.TrainingEventLogger`: append-only JSONL events
  with common timestamp, modality, event, step, metrics, and metadata fields.

## Checkpoint format

The current format identifier is `genomeai.training_checkpoint`, schema
version `1`. Files contain:

- model and training configuration snapshots and SHA-256 fingerprints;
- model weights and optional optimizer, scheduler, and AMP scaler state;
- a structured `TrainingState`;
- random-number-generator states;
- optional caller-provided metadata and a UTC save timestamp.

Writes use a temporary file in the destination directory followed by an
atomic replace. Use separate output directories per modality/run.

## Resume safety

A load validates format, schema version, modality, and the stored model-config
fingerprint before loading model weights. When an expected model config is
provided, it must match exactly. This intentionally protects architecture and
tokenizer compatibility. Training config is retained for audit; callers may
decide which runtime-only fields (for example, a larger cumulative max-step
target) are safe to change.

Legacy V1/V2 checkpoints are not implicitly converted. Continue using the
original trainer to resume them. A later migration tool must be explicit,
model-specific, and backed by fixture checkpoints and parity tests.

PyTorch checkpoint deserialization uses pickle-backed serialization. Only
load files from trusted local sources; never load user-supplied or downloaded
untrusted checkpoint files.

## Usage

```python
from genome_training import CheckpointManager, TrainingState, TrainingEventLogger

manager = CheckpointManager("checkpoints/dna-v3", modality="dna")
state = TrainingState(modality="dna", global_step=100)

manager.save(
    model=model,
    optimizer=optimizer,
    scheduler=scheduler,
    scaler=scaler,
    state=state,
    model_config=model_config.to_dict(),
    training_config=training_config.to_dict(),
)

restored_state, metadata = manager.load(
    model=model,
    optimizer=optimizer,
    scheduler=scheduler,
    scaler=scaler,
    expected_model_config=model_config.to_dict(),
    device=device,
)

logger = TrainingEventLogger("checkpoints/dna-v3/events.jsonl", "dna")
logger.log("train", step=state.global_step, metrics={"loss": 1.23})
```

Pass `restore_rng=False` when inspecting a checkpoint without wanting to
change the current process's random streams. The loader returns a
`TrainingState` and audit metadata; it does not create a DataLoader iterator
or promise exact mid-epoch replay. Exact replay requires sampler/dataset
state integration and is deferred.

## Validation

Run:

```powershell
python -m unittest discover -s tests -p "test_unified_training_infrastructure.py" -v
python -m unittest discover -s tests -v
```

Phase 2 tests cover state serialization, deterministic config fingerprints,
checkpoint round-trip, modality/config mismatch rejection, explicit legacy
checkpoint rejection, RNG restoration, and JSONL logger behavior.
