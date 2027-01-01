from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from genome_models.protein.config import ProteinConfig, ProteinTrainingConfig
from genome_models.protein.dataset import (
    AminoAcidTokenizer,
    ProteinMaskedDataset,
    create_protein_dataloader,
)
from genome_models.protein.model import ProteinTransformer
from genome_training.checkpoint import (
    CHECKPOINT_FORMAT,
    CheckpointCompatibilityError,
    CheckpointManager,
)
from genome_training.logging import TrainingEventLogger
from genome_training.state import TrainingState


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a protein amino-acid Transformer with MLM."
    )
    parser.add_argument("--resume", nargs="?", const="auto", default=None)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--precision",
        choices=("auto", "bf16", "fp16", "fp32"),
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
    )
    parser.add_argument("--output-dir")
    parser.add_argument("--train-path")
    parser.add_argument("--validation-path")
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--eval-interval", type=int)
    parser.add_argument("--save-interval", type=int)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def select_precision(
    requested: str,
    device: torch.device,
) -> tuple[torch.dtype | None, bool]:
    if device.type != "cuda" or requested == "fp32":
        return None, False
    bf16_supported = torch.cuda.is_bf16_supported()
    if requested == "bf16":
        if not bf16_supported:
            raise RuntimeError("BF16 was requested but the GPU does not support it.")
        return torch.bfloat16, False
    if requested == "fp16":
        return torch.float16, True
    if bf16_supported:
        return torch.bfloat16, False
    return torch.float16, True


def resolve_warmup_steps(
    max_steps: int,
    ratio: float,
    explicit: int | None,
) -> int:
    if explicit is not None:
        if not 0 <= explicit < max_steps:
            raise ValueError("warmup-steps must be in [0, max_steps).")
        return explicit
    if not 0.0 <= ratio < 1.0:
        raise ValueError("warmup-ratio must be in [0, 1).")
    return min(max_steps - 1, int(max_steps * ratio))


def evaluate(
    model: ProteinTransformer,
    loader,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_targets = 0
    total_batches = 0
    skipped_batches = 0
    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            target_count = int(labels.ne(-100).sum().item())
            if target_count == 0:
                skipped_batches += 1
                continue
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ):
                output = model(input_ids, attention_mask, labels)
            loss = output["loss"]
            if not torch.isfinite(loss):
                skipped_batches += 1
                continue
            total_loss += float(loss.float().item()) * target_count
            total_targets += target_count
            total_batches += 1
    return {
        "loss": total_loss / total_targets if total_targets else float("nan"),
        "target_tokens": float(total_targets),
        "batches": float(total_batches),
        "skipped_batches": float(skipped_batches),
    }


def save_checkpoint(
    manager: CheckpointManager,
    path: Path,
    model: ProteinTransformer,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    model_config: ProteinConfig,
    training_config: ProteinTrainingConfig,
    state: TrainingState,
) -> None:
    manager.save(
        model=model,
        state=state,
        model_config=model_config.to_dict(),
        training_config=training_config.to_dict(),
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        extra={"legacy_model_type": "protein_amino_acid_mlm"},
        path=path,
    )


def load_legacy_checkpoint(
    path: Path,
    model: ProteinTransformer,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    device: torch.device,
) -> tuple[TrainingState, float]:
    """Load checkpoints written by the pre-unification Protein MLM trainer."""
    # Legacy checkpoints contain Python RNG tuples and are trusted local files.
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("model_type") != "protein_amino_acid_mlm":
        raise CheckpointCompatibilityError(
            f"Unsupported legacy protein checkpoint: {path}"
        )
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if checkpoint.get("scaler_state_dict"):
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    if checkpoint.get("python_rng_state") is not None:
        random.setstate(checkpoint["python_rng_state"])
    if checkpoint.get("torch_rng_state") is not None:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if torch.cuda.is_available() and checkpoint.get("cuda_rng_state") is not None:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
    step = int(checkpoint.get("completed_step", 0))
    best_loss = float(checkpoint.get("best_validation_loss", float("inf")))
    state = TrainingState(
        modality="protein",
        global_step=step,
        best_metric=best_loss if math.isfinite(best_loss) else None,
    )
    return state, best_loss


def load_checkpoint(
    path: Path,
    manager: CheckpointManager,
    model: ProteinTransformer,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    device: torch.device,
    model_config: ProteinConfig,
) -> tuple[TrainingState, float]:
    # The legacy format is detected explicitly so old user checkpoints remain
    # resumable. New checkpoints always go through the versioned manager.
    # Unified checkpoints contain Python/NumPy RNG state. These are trusted
    # local artifacts and must be inspected with the manager's trusted-load policy.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and checkpoint.get("format") == CHECKPOINT_FORMAT:
        state, metadata = manager.load(
            path,
            model=model,
            device=device,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            expected_model_config=model_config.to_dict(),
        )
        best_loss = (
            float(state.best_metric)
            if state.best_metric is not None
            else float("inf")
        )
        return state, best_loss

    state, best_loss = load_legacy_checkpoint(
        path,
        model,
        optimizer,
        scheduler,
        scaler,
        device,
    )
    return state, best_loss


def main() -> int:
    args = parse_args()
    model_config = ProteinConfig()
    training_config = ProteinTrainingConfig()

    if args.max_steps is not None:
        training_config.max_steps = args.max_steps
    if args.batch_size is not None:
        training_config.batch_size = args.batch_size
    if args.precision is not None:
        training_config.precision = args.precision
    if args.output_dir is not None:
        training_config.output_dir = args.output_dir
    if args.train_path is not None:
        training_config.train_path = args.train_path
    if args.validation_path is not None:
        training_config.validation_path = args.validation_path
    if args.eval_interval is not None:
        training_config.eval_interval = args.eval_interval
    if args.save_interval is not None:
        training_config.save_interval = args.save_interval

    training_config.warmup_steps = resolve_warmup_steps(
        training_config.max_steps,
        args.warmup_ratio,
        args.warmup_steps,
    )
    training_config.max_length = model_config.max_length
    training_config.__post_init__()

    set_seed(training_config.seed)
    device = get_device(args.device)
    autocast_dtype, use_scaler = select_precision(
        training_config.precision,
        device,
    )
    tokenizer = AminoAcidTokenizer()
    train_dataset = ProteinMaskedDataset(
        training_config.train_path,
        tokenizer=tokenizer,
        max_length=training_config.max_length,
        mask_probability=training_config.mask_probability,
        min_window_tokens=training_config.min_window_tokens,
        seed=training_config.seed,
    )
    validation_dataset = ProteinMaskedDataset(
        training_config.validation_path,
        tokenizer=tokenizer,
        max_length=training_config.max_length,
        mask_probability=training_config.mask_probability,
        min_window_tokens=training_config.min_window_tokens,
        seed=training_config.seed,
    )
    train_loader = create_protein_dataloader(
        train_dataset,
        batch_size=training_config.batch_size,
        shuffle=True,
        num_workers=training_config.num_workers,
        pin_memory=training_config.pin_memory,
        seed=training_config.seed,
    )
    validation_loader = create_protein_dataloader(
        validation_dataset,
        batch_size=training_config.batch_size,
        shuffle=False,
        num_workers=training_config.num_workers,
        pin_memory=training_config.pin_memory,
        seed=training_config.seed,
    )

    model = ProteinTransformer(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        betas=training_config.betas,
        eps=training_config.eps,
        weight_decay=training_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: (
            min(1.0, (step + 1) / max(1, training_config.warmup_steps))
            if step < training_config.warmup_steps
            else 0.5
            * (
                1.0
                + math.cos(
                    math.pi
                    * (step - training_config.warmup_steps)
                    / max(
                        1,
                        training_config.max_steps - training_config.warmup_steps,
                    )
                )
            )
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    output_dir = Path(training_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manager = CheckpointManager(output_dir, modality="protein")
    latest_path = manager.latest_path
    best_path = manager.best_path
    log_path = output_dir / "training_log.jsonl"
    global_step = 0
    best_loss = float("inf")
    state = TrainingState(modality="protein")

    if args.resume:
        resume_path = latest_path if args.resume == "auto" else Path(args.resume)
        if not resume_path.exists():
            raise FileNotFoundError(resume_path)
        state, best_loss = load_checkpoint(
            resume_path,
            manager,
            model,
            optimizer,
            scheduler,
            scaler,
            device,
            model_config,
        )
        global_step = state.global_step
        print(f"Resumed protein training at step {global_step} from {resume_path}")

    event_logger = TrainingEventLogger(
        log_path,
        modality="protein",
        resume=bool(args.resume),
    )

    print(
        f"Protein MLM | Device: {device} | Precision: "
        f"{autocast_dtype if autocast_dtype else 'FP32'} | "
        f"Train windows: {len(train_dataset):,} | "
        f"Validation windows: {len(validation_dataset):,}"
    )
    model.train()
    optimizer.zero_grad(set_to_none=True)
    epoch = state.epoch
    micro_batches = 0
    accumulated_loss = 0.0
    accumulated_targets = 0

    try:
        while global_step < training_config.max_steps:
            train_dataset.set_epoch(epoch)
            for batch in train_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                targets = int(labels.ne(-100).sum().item())
                if targets == 0:
                    continue
                with torch.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype,
                    enabled=autocast_dtype is not None,
                ):
                    output = model(input_ids, attention_mask, labels)
                loss = output["loss"] / training_config.gradient_accumulation_steps
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                micro_batches += 1
                accumulated_loss += float(output["loss"].detach().float().item()) * targets
                accumulated_targets += targets
                if micro_batches < training_config.gradient_accumulation_steps:
                    continue

                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    training_config.max_grad_norm,
                )
                if scaler.is_enabled():
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    did_update = scaler.get_scale() >= previous_scale
                else:
                    optimizer.step()
                    did_update = True

                optimizer.zero_grad(set_to_none=True)
                micro_batches = 0
                if not did_update:
                    state.skipped_updates += 1
                    accumulated_loss = 0.0
                    accumulated_targets = 0
                    event_logger.log(
                        "optimizer_update_skipped",
                        step=global_step,
                        metrics={"skipped_updates": state.skipped_updates},
                    )
                    continue

                scheduler.step()
                global_step += 1
                state.global_step = global_step
                state.epoch = epoch
                state.micro_step = 0
                train_loss = accumulated_loss / max(1, accumulated_targets)
                accumulated_loss = 0.0
                accumulated_targets = 0

                if global_step == 1 or global_step % training_config.log_interval == 0:
                    learning_rate = optimizer.param_groups[0]["lr"]
                    event_logger.log(
                        "train_step",
                        step=global_step,
                        metrics={
                            "train_loss": train_loss,
                            "learning_rate": learning_rate,
                        },
                    )
                    print(
                        f"Step {global_step}/{training_config.max_steps} "
                        f"| Train Loss {train_loss:.6f}"
                        f" | Learning Rate {learning_rate:.2e}"
                    )

                if (
                    global_step % training_config.eval_interval == 0
                    or global_step == training_config.max_steps
                ):
                    metrics = evaluate(
                        model,
                        validation_loader,
                        device,
                        autocast_dtype,
                    )
                    val_loss = metrics["loss"]
                    print(
                        f"[VALIDATION] Step {global_step} | "
                        f"Loss {val_loss:.6f} | "
                        f"Targets {int(metrics['target_tokens']):,}"
                    )
                    event_logger.log(
                        "validation",
                        step=global_step,
                        metrics={
                            "validation_loss": val_loss,
                            "validation_target_tokens": metrics["target_tokens"],
                            "validation_batches": metrics["batches"],
                            "validation_skipped_batches": metrics["skipped_batches"],
                        },
                    )
                    if math.isfinite(val_loss) and val_loss < best_loss:
                        best_loss = val_loss
                        state.best_metric = best_loss
                        save_checkpoint(
                            manager,
                            best_path,
                            model,
                            optimizer,
                            scheduler,
                            scaler,
                            model_config,
                            training_config,
                            state,
                        )
                    model.train()

                if (
                    global_step % training_config.save_interval == 0
                    or global_step == training_config.max_steps
                ):
                    state.best_metric = best_loss if math.isfinite(best_loss) else None
                    save_checkpoint(
                        manager,
                        latest_path,
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        model_config,
                        training_config,
                        state,
                    )
                if global_step >= training_config.max_steps:
                    break
            epoch += 1
            state.epoch = epoch
    finally:
        train_dataset.close()
        validation_dataset.close()

    print(
        f"Protein MLM complete: step={global_step}, "
        f"best_validation_loss={best_loss:.6f}, output={output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
