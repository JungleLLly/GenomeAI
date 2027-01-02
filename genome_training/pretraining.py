from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Mapping

from genome_data import AlignmentDatasetIndex, AlignmentPairDataset, create_alignment_dataloader
from genome_models.alignment import MultimodalAlignmentEncoder
from genome_models.fusion import CrossModalFusion
from genome_models.contrastive import MultimodalContrastiveLoss
from genome_training.multimodal_alignment import (
    AlignmentTrainingConfig,
    MultimodalAlignmentTrainer,
)


_MODALITIES = {"dna", "rna", "protein", "text"}


@dataclass(frozen=True)
class MultimodalPretrainingConfig:
    """Reproducible orchestration settings; model/tokenizer construction stays caller-owned."""

    alignment_jsonl: str
    record_paths: Mapping[str, str]
    max_lengths: Mapping[str, int]
    input_dims: Mapping[str, int]
    output_dir: str = "checkpoints/multimodal_alignment"
    train_batch_size: int = 2
    validation_batch_size: int = 8
    grad_accumulation_steps: int = 8
    num_workers: int = 0
    pin_memory: bool = True
    singleton_policy: str = "error"
    projection_dim: int = 128
    fusion_dim: int | None = None
    fusion_num_layers: int = 1
    fusion_num_heads: int = 4
    fusion_dropout: float = 0.1
    temperature: float = 0.07
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_steps: int = 0
    scheduler: str = "cosine"
    precision: str = "auto"
    device: str = "auto"
    seed: int = 42
    epochs: int = 1
    max_steps: int | None = None
    save_every_steps: int = 0
    freeze_encoders: bool = False
    log_every_batches: int = 100

    def __post_init__(self) -> None:
        if not self.alignment_jsonl:
            raise ValueError("alignment_jsonl is required.")
        for name, mapping in (
            ("record_paths", self.record_paths),
            ("max_lengths", self.max_lengths),
            ("input_dims", self.input_dims),
        ):
            if set(mapping) != _MODALITIES:
                raise ValueError(f"{name} must define exactly dna, rna, protein, and text.")
        if any(not isinstance(path, str) or not path for path in self.record_paths.values()):
            raise ValueError("Every record path must be a non-empty string.")
        for name, mapping in (("max_lengths", self.max_lengths), ("input_dims", self.input_dims)):
            if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in mapping.values()):
                raise ValueError(f"Every {name} value must be a positive integer.")
        if self.train_batch_size < 2 or self.validation_batch_size < 2:
            raise ValueError("train_batch_size and validation_batch_size must both be >= 2.")
        if self.grad_accumulation_steps <= 0 or self.num_workers < 0:
            raise ValueError("grad_accumulation_steps must be positive and num_workers non-negative.")
        if self.projection_dim <= 0 or self.epochs <= 0:
            raise ValueError("projection_dim and epochs must be positive.")
        if self.fusion_dim is not None:
            if isinstance(self.fusion_dim, bool) or not isinstance(self.fusion_dim, int) or self.fusion_dim <= 0:
                raise ValueError("fusion_dim must be a positive integer when enabled.")
            if self.fusion_num_layers <= 0 or self.fusion_num_heads <= 0:
                raise ValueError("fusion_num_layers and fusion_num_heads must be positive.")
            if self.fusion_dim % self.fusion_num_heads != 0:
                raise ValueError("fusion_dim must be divisible by fusion_num_heads.")
            if not 0.0 <= self.fusion_dropout < 1.0:
                raise ValueError("fusion_dropout must be in [0, 1).")
        if self.max_steps is not None and self.max_steps <= 0:
            raise ValueError("max_steps must be positive when supplied.")
        if self.save_every_steps < 0:
            raise ValueError("save_every_steps cannot be negative.")
        if not isinstance(self.freeze_encoders, bool):
            raise TypeError("freeze_encoders must be a boolean.")
        if isinstance(self.log_every_batches, bool) or not isinstance(self.log_every_batches, int) or self.log_every_batches <= 0:
            raise ValueError("log_every_batches must be a positive integer.")
        if self.singleton_policy not in {"error", "drop"}:
            raise ValueError("singleton_policy must be 'error' or 'drop'.")
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.temperature <= 0:
            raise ValueError("learning_rate and temperature must be positive; weight_decay non-negative.")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps cannot be negative.")
        if self.scheduler not in {"cosine", "linear", "constant"}:
            raise ValueError("scheduler must be cosine, linear, or constant.")
        if self.precision not in {"auto", "bf16", "fp16", "fp32"}:
            raise ValueError("precision must be auto, bf16, fp16, or fp32.")
        if self.device not in {"auto", "cuda", "cpu"}:
            raise ValueError("device must be auto, cuda, or cpu.")

    def save_json(self, path: str | Path) -> Path:
        """Write the resolved run configuration for audit/reproduction."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = asdict(self)
        payload["record_paths"] = dict(self.record_paths)
        payload["max_lengths"] = dict(self.max_lengths)
        payload["input_dims"] = dict(self.input_dims)
        destination.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return destination


@dataclass
class MultimodalPretrainingRun:
    trainer: MultimodalAlignmentTrainer
    train_dataset: AlignmentPairDataset
    validation_dataset: AlignmentPairDataset
    train_loader: Any
    validation_loader: Any
    history: list[dict[str, Any]]


def run_multimodal_pretraining(
    config: MultimodalPretrainingConfig,
    *,
    encoders: Mapping[str, Any],
    tokenizers: Mapping[str, Any],
    resume_from: str | Path | None = None,
) -> MultimodalPretrainingRun:
    """Build split-safe loaders and run joint contrastive pretraining.

    Encoder adapters and tokenizers are deliberately injected by the caller:
    pretrained checkpoint formats and tokenizer implementations are modality-
    specific and must not be guessed or silently initialized here.
    """
    if set(encoders) != _MODALITIES or set(tokenizers) != _MODALITIES:
        raise ValueError("encoders and tokenizers must define exactly all four modalities.")
    for modality, adapter in encoders.items():
        if getattr(adapter, "modality", None) != modality or not callable(getattr(adapter, "encode", None)):
            raise ValueError(f"Invalid encoder adapter for modality {modality!r}.")

    # Build one shared index for train and validation. The test split is
    # intentionally not indexed or loaded during pretraining.
    dataset_index = AlignmentDatasetIndex(
        config.alignment_jsonl,
        record_paths=config.record_paths,
        splits=("train", "validation"),
        progress=True,
    )
    train_dataset = AlignmentPairDataset(
        config.alignment_jsonl,
        record_paths=config.record_paths,
        tokenizers=tokenizers,
        split="train",
        max_lengths=config.max_lengths,
        index=dataset_index,
    )
    validation_dataset = AlignmentPairDataset(
        config.alignment_jsonl,
        record_paths=config.record_paths,
        tokenizers=tokenizers,
        split="validation",
        max_lengths=config.max_lengths,
        index=dataset_index,
    )
    train_loader = create_alignment_dataloader(
        train_dataset,
        batch_size=config.train_batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        seed=config.seed,
        group_by_modality_pair=True,
        singleton_policy=config.singleton_policy,
    )
    # Validation is deterministic but still pair-aware: mixed-modality batches
    # could fragment a valid pair group into singletons with no InfoNCE signal.
    validation_loader = create_alignment_dataloader(
        validation_dataset,
        batch_size=config.validation_batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        seed=config.seed,
        group_by_modality_pair=True,
        singleton_policy="error",
    )

    fusion = None
    objective_input_dims = config.input_dims
    if config.fusion_dim is not None:
        fusion = CrossModalFusion(
            config.input_dims,
            fusion_dim=config.fusion_dim,
            num_layers=config.fusion_num_layers,
            num_heads=config.fusion_num_heads,
            dropout=config.fusion_dropout,
        )
        objective_input_dims = {modality: config.fusion_dim for modality in _MODALITIES}

    alignment_encoder = MultimodalAlignmentEncoder(encoders, fusion=fusion)
    objective = MultimodalContrastiveLoss(
        objective_input_dims,
        projection_dim=config.projection_dim,
        temperature=config.temperature,
    )
    training_config = AlignmentTrainingConfig(
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        grad_accumulation_steps=config.grad_accumulation_steps,
        warmup_steps=config.warmup_steps,
        scheduler=config.scheduler,
        precision=config.precision,
        device=config.device,
        seed=config.seed,
        freeze_encoders=config.freeze_encoders,
    )
    trainer = MultimodalAlignmentTrainer(alignment_encoder, objective, config=training_config)
    output_dir = Path(config.output_dir)
    config.save_json(output_dir / "run_config.json")
    try:
        history = trainer.fit(
            train_loader,
            validation_loader,
            epochs=config.epochs,
            checkpoint_dir=output_dir,
            max_steps=config.max_steps,
            save_every_steps=config.save_every_steps,
            resume_from=resume_from,
            log_every_batches=config.log_every_batches,
        )
    except BaseException:
        # Lazy JSONL handles must be released even when tokenization or training
        # fails; otherwise TemporaryDirectory cleanup fails on Windows.
        train_dataset.close()
        validation_dataset.close()
        raise
    return MultimodalPretrainingRun(
        trainer=trainer,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        train_loader=train_loader,
        validation_loader=validation_loader,
        history=history,
    )
