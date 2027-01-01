"""Shared training-state, checkpoint, and event-logging infrastructure."""

from .checkpoint import (
    CHECKPOINT_FORMAT,
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointCompatibilityError,
    CheckpointManager,
    capture_rng_state,
    config_fingerprint,
    restore_rng_state,
)
from .logging import TrainingEventLogger
from .state import TrainingState
from .multimodal_alignment import AlignmentTrainingConfig, MultimodalAlignmentTrainer

__all__ = [
    "CHECKPOINT_FORMAT",
    "CHECKPOINT_SCHEMA_VERSION",
    "CheckpointCompatibilityError",
    "CheckpointManager",
    "AlignmentTrainingConfig",
    "MultimodalAlignmentTrainer",
    "TrainingEventLogger",
    "TrainingState",
    "capture_rng_state",
    "config_fingerprint",
    "restore_rng_state",
]
