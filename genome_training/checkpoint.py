from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
from typing import Any, Mapping

import torch

from .state import TrainingState


CHECKPOINT_FORMAT = "genomeai.training_checkpoint"
CHECKPOINT_SCHEMA_VERSION = 1
SUPPORTED_MODALITIES = {"text", "dna", "rna", "protein"}


class CheckpointCompatibilityError(ValueError):
    """Raised when a checkpoint cannot safely resume the requested run."""


def _canonical_json(value: Mapping[str, Any] | None) -> str:
    return json.dumps(
        value or {},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        default=str,
    )


def config_fingerprint(config: Mapping[str, Any] | None) -> str:
    """Return a stable SHA-256 fingerprint for a JSON-compatible config."""
    return hashlib.sha256(_canonical_json(config).encode("utf-8")).hexdigest()


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy (when installed), CPU Torch and CUDA RNG states."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    try:
        import numpy as np
        state["numpy"] = np.random.get_state()
    except ImportError:
        state["numpy"] = None
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore all RNG streams available in the saved checkpoint."""
    if state.get("python") is not None:
        random.setstate(state["python"])
    if state.get("torch_cpu") is not None:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if state.get("torch_cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    if state.get("numpy") is not None:
        try:
            import numpy as np
            np.random.set_state(state["numpy"])
        except ImportError:
            pass


class CheckpointManager:
    """
    Atomic, versioned checkpoint I/O shared by text and sequence trainers.

    Only load checkpoints from trusted sources: PyTorch checkpoint files use
    pickle-backed serialization and may execute code when deserialized.
    """

    def __init__(self, output_dir: str | Path, modality: str):
        modality = modality.strip().lower()
        if modality not in SUPPORTED_MODALITIES:
            raise ValueError(f"Unsupported modality: {modality!r}")
        self.output_dir = Path(output_dir)
        self.modality = modality

    @property
    def latest_path(self) -> Path:
        return self.output_dir / "latest.pt"

    @property
    def best_path(self) -> Path:
        return self.output_dir / "best.pt"

    def save(
        self,
        *,
        model: torch.nn.Module,
        state: TrainingState,
        model_config: Mapping[str, Any],
        training_config: Mapping[str, Any],
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        scaler: Any | None = None,
        extra: Mapping[str, Any] | None = None,
        path: str | Path | None = None,
    ) -> Path:
        if state.modality != self.modality:
            raise ValueError(
                f"State modality {state.modality!r} does not match manager "
                f"modality {self.modality!r}."
            )

        destination = Path(path) if path is not None else self.latest_path
        destination.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "format": CHECKPOINT_FORMAT,
            "schema_version": CHECKPOINT_SCHEMA_VERSION,
            "modality": self.modality,
            "global_step": state.global_step,
            "training_state": state.to_dict(),
            "model_config": dict(model_config),
            "model_config_sha256": config_fingerprint(model_config),
            "training_config": dict(training_config),
            "training_config_sha256": config_fingerprint(training_config),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": (
                scaler.state_dict()
                if scaler is not None and getattr(scaler, "is_enabled", lambda: True)()
                else None
            ),
            "rng_state": capture_rng_state(),
            "extra": dict(extra or {}),
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        }

        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=str(destination.parent),
        )
        os.close(fd)
        temporary_path = Path(temporary_name)
        try:
            torch.save(payload, temporary_path)
            os.replace(temporary_path, destination)
        finally:
            if temporary_path.exists():
                temporary_path.unlink()
        return destination

    def load(
        self,
        path: str | Path | None = None,
        *,
        model: torch.nn.Module,
        device: torch.device | str = "cpu",
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: Any | None = None,
        scaler: Any | None = None,
        expected_model_config: Mapping[str, Any] | None = None,
        restore_rng: bool = True,
        strict_model: bool = True,
    ) -> tuple[TrainingState, dict[str, Any]]:
        source = Path(path) if path is not None else self.latest_path
        if not source.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {source}")

        # Checkpoints are trusted local artifacts; never load untrusted files.
        try:
            payload = torch.load(source, map_location=device, weights_only=False)
        except TypeError:  # Compatibility with older PyTorch releases.
            payload = torch.load(source, map_location=device)

        if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
            raise CheckpointCompatibilityError(
                "Not a GenomeAI unified checkpoint. Legacy checkpoints are not "
                "silently migrated; continue using their original trainer."
            )
        version = payload.get("schema_version")
        if version != CHECKPOINT_SCHEMA_VERSION:
            raise CheckpointCompatibilityError(
                f"Unsupported checkpoint schema version: {version!r}."
            )
        if payload.get("modality") != self.modality:
            raise CheckpointCompatibilityError(
                f"Checkpoint modality {payload.get('modality')!r} does not match "
                f"requested modality {self.modality!r}."
            )

        saved_model_config = payload.get("model_config", {})
        saved_fingerprint = payload.get("model_config_sha256")
        if saved_fingerprint != config_fingerprint(saved_model_config):
            raise CheckpointCompatibilityError("Stored model-config fingerprint is invalid.")
        if expected_model_config is not None:
            if config_fingerprint(expected_model_config) != saved_fingerprint:
                raise CheckpointCompatibilityError(
                    "Model configuration differs from the checkpoint. "
                    "Model architecture/tokenizer settings must match to resume."
                )

        model.load_state_dict(payload["model_state_dict"], strict=strict_model)

        if optimizer is not None:
            state = payload.get("optimizer_state_dict")
            if state is None:
                raise CheckpointCompatibilityError("Checkpoint has no optimizer state.")
            optimizer.load_state_dict(state)
        if scheduler is not None:
            state = payload.get("scheduler_state_dict")
            if state is None:
                raise CheckpointCompatibilityError("Checkpoint has no scheduler state.")
            scheduler.load_state_dict(state)
        if scaler is not None and payload.get("scaler_state_dict") is not None:
            scaler.load_state_dict(payload["scaler_state_dict"])

        if restore_rng and payload.get("rng_state") is not None:
            restore_rng_state(payload["rng_state"])

        training_state = TrainingState.from_dict(payload["training_state"])
        if training_state.modality != self.modality:
            raise CheckpointCompatibilityError("Training-state modality is inconsistent.")

        metadata = {
            "model_config": saved_model_config,
            "training_config": payload.get("training_config", {}),
            "extra": payload.get("extra", {}),
            "saved_at_utc": payload.get("saved_at_utc"),
            "schema_version": version,
        }
        return training_state, metadata
