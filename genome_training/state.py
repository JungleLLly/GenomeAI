from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class TrainingState:
    """Serializable progress metadata shared by all modality trainers."""

    modality: str
    global_step: int = 0
    epoch: int = 0
    micro_step: int = 0
    best_metric: float | None = None
    best_metric_name: str = "validation_loss"
    run_id: str | None = None
    skipped_updates: int = 0

    def __post_init__(self) -> None:
        self.modality = self.modality.strip().lower()
        if self.modality not in {"text", "dna", "rna", "protein"}:
            raise ValueError(f"Unsupported modality: {self.modality!r}")
        for name in ("global_step", "epoch", "micro_step", "skipped_updates"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative.")
        if not self.best_metric_name.strip():
            raise ValueError("best_metric_name must be non-empty.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainingState":
        return cls(**data)
