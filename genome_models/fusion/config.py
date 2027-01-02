from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping


@dataclass
class FusionConfig:
    """Configuration for projecting modality encoders into a shared fusion space."""

    input_dims: Mapping[str, int]
    fusion_dim: int = 256
    num_layers: int = 2
    num_heads: int = 8
    dim_feedforward: int = 1024
    dropout: float = 0.1

    def __post_init__(self) -> None:
        required = {"text", "dna", "rna", "protein"}
        if set(self.input_dims) != required:
            raise ValueError(
                "input_dims must define exactly text, dna, rna and protein."
            )
        if any(not isinstance(value, int) or value <= 0 for value in self.input_dims.values()):
            raise ValueError("Every modality input dimension must be a positive integer.")
        if self.fusion_dim <= 0:
            raise ValueError("fusion_dim must be positive.")
        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        if self.num_heads <= 0 or self.fusion_dim % self.num_heads != 0:
            raise ValueError("fusion_dim must be divisible by positive num_heads.")
        if self.dim_feedforward <= 0:
            raise ValueError("dim_feedforward must be positive.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

    def to_dict(self) -> dict:
        return asdict(self)
