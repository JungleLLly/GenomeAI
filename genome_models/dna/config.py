
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any
import json


@dataclass
class DNAConfig:
    """DNA Transformer model configuration."""

    vocab_size: int = 4101

    pad_token_id: int = 0
    unk_token_id: int = 1
    mask_token_id: int = 2
    cls_token_id: int = 3
    sep_token_id: int = 4

    kmer_size: int = 6
    stride: int = 1

    max_length: int = 1024

    d_model: int = 1024
    num_layers: int = 6
    num_heads: int = 8
    dim_feedforward: int = 1024

    dropout: float = 0.1
    layer_norm_eps: float = 1e-5

    activation: str = "gelu"
    norm_first: bool = True

    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

        if self.max_length <= 0:
            raise ValueError("max_length must be positive.")

        if self.d_model <= 0:
            raise ValueError("d_model must be positive.")

        if self.num_layers <= 0:
            raise ValueError("num_layers must be positive.")

        if self.num_heads <= 0:
            raise ValueError("num_heads must be positive.")

        if self.d_model % self.num_heads != 0:
            raise ValueError(
                "d_model must be divisible by num_heads."
            )

        if self.dim_feedforward <= 0:
            raise ValueError(
                "dim_feedforward must be positive."
            )

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(
                "dropout must be in [0, 1)."
            )

        if self.kmer_size <= 0 or self.stride <= 0:
            raise ValueError(
                "kmer_size and stride must be positive."
            )

        if self.vocab_size != 4 ** self.kmer_size + 5:
            raise ValueError(
                "vocab_size must equal 4**kmer_size + 5 "
                "for the current DNAKmerTokenizer."
            )

        special_ids = {
            self.pad_token_id,
            self.unk_token_id,
            self.mask_token_id,
            self.cls_token_id,
            self.sep_token_id,
        }

        if len(special_ids) != 5:
            raise ValueError(
                "Special token IDs must be unique."
            )

        if min(special_ids) < 0 or max(special_ids) >= self.vocab_size:
            raise ValueError(
                "Special token IDs must be within vocabulary."
            )

        if self.activation not in ("relu", "gelu"):
            raise ValueError(
                "activation must be 'relu' or 'gelu'."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DNAConfig":
        allowed = {
            field.name
            for field in fields(cls)
        }

        filtered = {
            key: value
            for key, value in data.items()
            if key in allowed
        }

        return cls(**filtered)

    @classmethod
    def from_json(cls, path: str | Path) -> "DNAConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            raise ValueError("Model config JSON must be an object.")

        return cls.from_dict(data)

    def save_json(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as f:
            json.dump(
                self.to_dict(),
                f,
                indent=2,
                ensure_ascii=False,
            )


@dataclass
class DNATrainingConfig:
    """DNA MLM training configuration."""

    train_path: str = "data/processed/dna/train.jsonl"
    validation_path: str = "data/processed/dna/validation.jsonl"

    output_dir: str = "checkpoints/dna"

    batch_size: int = 2
    gradient_accumulation_steps: int = 8

    num_workers: int = 0
    pin_memory: bool = True

    learning_rate: float = 3e-4
    weight_decay: float = 0.01

    betas: tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8

    max_steps: int = 1000
    warmup_steps: int = 100

    eval_interval: int = 100
    save_interval: int = 100

    max_grad_norm: float = 1.0

    max_length: int = 1024

    mask_probability: float = 0.15
    mean_span_length: float = 3.0
    min_window_tokens: int = 32

    seed: int = 42

    precision: str = "auto"

    log_interval: int = 10

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive.")

        if self.gradient_accumulation_steps <= 0:
            raise ValueError(
                "gradient_accumulation_steps must be positive."
            )

        if self.max_steps <= 0:
            raise ValueError("max_steps must be positive.")

        if not 0 <= self.warmup_steps < self.max_steps:
            raise ValueError(
                "warmup_steps must be in [0, max_steps)."
            )

        if self.eval_interval <= 0 or self.save_interval <= 0:
            raise ValueError(
                "eval_interval and save_interval must be positive."
            )

        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")

        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative.")

        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be positive.")

        if self.precision not in ("auto", "bf16", "fp16", "fp32"):
            raise ValueError(
                "precision must be auto, bf16, fp16 or fp32."
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
    ) -> "DNATrainingConfig":

        allowed = {
            field.name
            for field in fields(cls)
        }

        filtered = {
            key: value
            for key, value in data.items()
            if key in allowed
        }

        if "betas" in filtered:
            filtered["betas"] = tuple(filtered["betas"])

        return cls(**filtered)
