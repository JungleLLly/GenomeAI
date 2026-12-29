
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from genome_models.dna.config import (
    DNAConfig,
    DNATrainingConfig,
)

from genome_models.dna.dataset import (
    DNAKmerTokenizer,
    DNAMaskedDataset,
    create_dna_dataloader,
)

from genome_models.dna.model import DNATransformer


# ============================================================
# Arguments
# ============================================================

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description="Train GenomeGPT DNA Transformer with MLM."
    )

    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        metavar="CHECKPOINT",
        help=(
            "Resume from CHECKPOINT. "
            "Without a value, use output_dir/latest.pt."
        ),
    )

    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum optimizer update steps.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Micro-batch size.",
    )

    parser.add_argument(
        "--precision",
        choices=("auto", "bf16", "fp16", "fp32"),
        default=None,
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for checkpoints and logs.",
    )

    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.10,
        help="Warmup ratio. Default: 0.10.",
    )

    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help=(
            "Explicit warmup steps. "
            "If provided, overrides --warmup-ratio."
        ),
    )

    parser.add_argument(
        "--eval-interval",
        type=int,
        default=None,
        help="Run validation every N optimizer steps.",
    )

    parser.add_argument(
        "--save-interval",
        type=int,
        default=None,
        help="Save latest checkpoint every N optimizer steps.",
    )

    return parser.parse_args()


# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed: int) -> None:

    random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Device and precision
# ============================================================

def get_device(requested: str) -> torch.device:

    if requested == "cpu":
        return torch.device("cpu")

    if requested == "cuda":

        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available."
            )

        return torch.device("cuda")

    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


def select_precision(
    requested: str,
    device: torch.device,
) -> tuple[torch.dtype | None, bool]:

    """
    Returns:
        autocast_dtype
        use_grad_scaler
    """

    if device.type != "cuda" or requested == "fp32":
        return None, False

    bf16_supported = torch.cuda.is_bf16_supported()

    if requested == "bf16":

        if not bf16_supported:
            raise RuntimeError(
                "BF16 was requested but the GPU does not support it."
            )

        return torch.bfloat16, False

    if requested == "fp16":
        return torch.float16, True

    # auto
    if bf16_supported:
        return torch.bfloat16, False

    return torch.float16, True


# ============================================================
# Warmup configuration
# ============================================================

def resolve_warmup_steps(
    max_steps: int,
    warmup_ratio: float = 0.10,
    explicit_warmup_steps: int | None = None,
) -> int:

    """
    Resolve warmup steps.

    Default:
        warmup_steps = ceil(max_steps * warmup_ratio)

    An explicit --warmup-steps overrides the ratio.

    The result is always smaller than max_steps because
    the cosine scheduler needs at least one decay step.
    """

    if max_steps <= 0:
        raise ValueError(
            "max_steps must be greater than zero."
        )

    if not 0.0 <= warmup_ratio <= 1.0:
        raise ValueError(
            "warmup_ratio must be between 0 and 1."
        )

    if explicit_warmup_steps is not None:

        if explicit_warmup_steps < 0:
            raise ValueError(
                "warmup_steps cannot be negative."
            )

        if explicit_warmup_steps >= max_steps:
            raise ValueError(
                "warmup_steps must be smaller than max_steps."
            )

        return explicit_warmup_steps

    if max_steps == 1:
        return 0

    if warmup_ratio == 0:
        return 0

    ratio_steps = math.ceil(
        max_steps * warmup_ratio
    )

    return min(
        ratio_steps,
        max_steps - 1,
    )


# ============================================================
# Learning rate scheduler
# ============================================================

def create_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
):

    """
    Linear warmup followed by cosine decay.

    Optimizer update 1:
        LR = base_lr / warmup_steps

    Optimizer update warmup_steps:
        LR = base_lr

    Final optimizer update:
        LR approaches zero.
    """

    if max_steps <= 0:
        raise ValueError(
            "max_steps must be greater than zero."
        )

    if warmup_steps < 0 or warmup_steps >= max_steps:
        raise ValueError(
            "warmup_steps must satisfy "
            "0 <= warmup_steps < max_steps."
        )

    def lr_lambda(current_step: int) -> float:

        if (
            warmup_steps > 0
            and current_step < warmup_steps
        ):

            return (
                float(current_step + 1)
                / float(warmup_steps)
            )

        progress = (
            current_step - warmup_steps
        ) / max(
            1,
            max_steps - warmup_steps,
        )

        progress = min(
            max(progress, 0.0),
            1.0,
        )

        return 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda,
    )


# ============================================================
# Checkpoint utilities
# ============================================================

def save_checkpoint(
    path: Path,
    model: DNATransformer,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    model_config: DNAConfig,
    train_config: DNATrainingConfig,
    step: int,
    best_val_loss: float,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint = {

        "step": step,

        "best_val_loss": best_val_loss,

        "model_config": model_config.to_dict(),

        "train_config": train_config.to_dict(),

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "scheduler_state_dict": scheduler.state_dict(),

        "scaler_state_dict": (
            scaler.state_dict()
            if scaler.is_enabled()
            else None
        ),

        "torch_rng_state": torch.get_rng_state(),

        "python_rng_state": random.getstate(),

        "cuda_rng_state": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),

        "saved_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    torch.save(
        checkpoint,
        temporary_path,
    )

    temporary_path.replace(path)


def load_checkpoint(
    path: Path,
    model: DNATransformer,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    device: torch.device,
) -> tuple[int, float]:

    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    scaler_state = checkpoint.get(
        "scaler_state_dict"
    )

    if scaler.is_enabled() and scaler_state is not None:
        scaler.load_state_dict(scaler_state)

    if "torch_rng_state" in checkpoint:
        torch.set_rng_state(
            checkpoint["torch_rng_state"].cpu()
        )

    if "python_rng_state" in checkpoint:
        random.setstate(
            checkpoint["python_rng_state"]
        )

    if (
        torch.cuda.is_available()
        and checkpoint.get("cuda_rng_state") is not None
    ):
        torch.cuda.set_rng_state_all(
            checkpoint["cuda_rng_state"]
        )

    step = int(
        checkpoint.get("step", 0)
    )

    best_val_loss = float(
        checkpoint.get(
            "best_val_loss",
            float("inf"),
        )
    )

    return step, best_val_loss


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def evaluate(
    model: DNATransformer,
    dataloader: DataLoader,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> dict[str, float]:

    model.eval()

    total_loss = 0.0
    total_targets = 0
    total_batches = 0
    skipped_batches = 0

    for batch in dataloader:

        input_ids = batch["input_ids"].to(
            device,
            non_blocking=True,
        )

        attention_mask = batch["attention_mask"].to(
            device,
            non_blocking=True,
        )

        labels = batch["labels"].to(
            device,
            non_blocking=True,
        )

        target_count = int(
            labels.ne(-100).sum().item()
        )

        if target_count == 0:
            skipped_batches += 1
            continue

        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=autocast_dtype is not None,
        ):

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

            loss = outputs["loss"]

        if not torch.isfinite(loss):
            skipped_batches += 1
            continue

        total_loss += (
            loss.detach().float().item()
            * target_count
        )

        total_targets += target_count
        total_batches += 1

    model.train()

    return {
        "loss": (
            total_loss / total_targets
            if total_targets
            else float("nan")
        ),

        "target_tokens": float(total_targets),

        "batches": float(total_batches),

        "skipped_batches": float(skipped_batches),
    }


# ============================================================
# Logging
# ============================================================

def append_jsonl(
    path: Path,
    data: dict[str, Any],
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "a",
        encoding="utf-8",
    ) as f:

        f.write(
            json.dumps(
                data,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )


def initialize_training_log(
    path: Path,
    resume: bool,
) -> None:

    """
    New training:
        Clear the selected output directory's log.

    Resume:
        Preserve the existing log and append new records.
    """

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if resume:

        if not path.exists():
            path.touch()

        print(
            f"[LOG] Resume mode: preserving log: {path}"
        )

    else:

        path.write_text(
            "",
            encoding="utf-8",
        )

        print(
            f"[LOG] New run: cleared log: {path}"
        )


# ============================================================
# Main
# ============================================================

def main() -> int:

    args = parse_args()

    # --------------------------------------------------------
    # Configurations
    # --------------------------------------------------------

    model_config = DNAConfig()

    train_config = DNATrainingConfig()

    if args.max_steps is not None:
        train_config.max_steps = args.max_steps

    if args.batch_size is not None:
        train_config.batch_size = args.batch_size

    if args.precision is not None:
        train_config.precision = args.precision

    if args.eval_interval is not None:
        train_config.eval_interval = args.eval_interval

    if args.save_interval is not None:
        train_config.save_interval = args.save_interval

    if args.output_dir is not None:
        train_config.output_dir = args.output_dir

    train_config.max_length = model_config.max_length

    # --------------------------------------------------------
    # Resolve warmup
    # --------------------------------------------------------

    train_config.warmup_steps = resolve_warmup_steps(
        max_steps=train_config.max_steps,
        warmup_ratio=args.warmup_ratio,
        explicit_warmup_steps=args.warmup_steps,
    )

    # Validate modified configuration.
    train_config.__post_init__()

    if train_config.eval_interval <= 0:
        raise ValueError(
            "eval_interval must be greater than zero."
        )

    if train_config.save_interval <= 0:
        raise ValueError(
            "save_interval must be greater than zero."
        )

    if train_config.gradient_accumulation_steps <= 0:
        raise ValueError(
            "gradient_accumulation_steps must be greater than zero."
        )

    # --------------------------------------------------------
    # Device and precision
    # --------------------------------------------------------

    device = get_device(args.device)

    autocast_dtype, use_scaler = select_precision(
        train_config.precision,
        device,
    )

    print("=" * 70)
    print("GenomeGPT DNA MLM Training")
    print("=" * 70)

    print(f"Device: {device}")

    if device.type == "cuda":

        print(
            f"GPU: {torch.cuda.get_device_name(device)}"
        )

        print(
            "VRAM: "
            f"{torch.cuda.get_device_properties(device).total_memory / 1024**3:.2f} GB"
        )

    print(
        "Precision: "
        f"{autocast_dtype if autocast_dtype else 'FP32'}"
    )

    print(
        f"Batch size: {train_config.batch_size}"
    )

    print(
        "Gradient accumulation: "
        f"{train_config.gradient_accumulation_steps}"
    )

    print(
        "Effective batch size: "
        f"{train_config.batch_size * train_config.gradient_accumulation_steps}"
    )

    print(
        f"Max optimizer steps: {train_config.max_steps}"
    )

    print(
        f"Warmup steps: {train_config.warmup_steps}"
    )

    print(
        "Warmup ratio: "
        f"{train_config.warmup_steps / train_config.max_steps:.1%}"
    )

    print(
        f"Learning rate: {train_config.learning_rate}"
    )

    print(
        f"Evaluation interval: {train_config.eval_interval}"
    )

    print(
        f"Checkpoint interval: {train_config.save_interval}"
    )

    print(
        f"Output directory: {train_config.output_dir}"
    )

    # --------------------------------------------------------
    # Seed
    # --------------------------------------------------------

    set_seed(train_config.seed)

    # --------------------------------------------------------
    # Paths
    # --------------------------------------------------------

    train_path = Path(
        train_config.train_path
    )

    validation_path = Path(
        train_config.validation_path
    )

    output_dir = Path(
        train_config.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    latest_path = output_dir / "latest.pt"

    best_path = output_dir / "best.pt"

    log_path = output_dir / "training_log.jsonl"

    # --------------------------------------------------------
    # Validate input files
    # --------------------------------------------------------

    if not train_path.is_file():
        raise FileNotFoundError(
            f"Training dataset not found: {train_path}"
        )

    if not validation_path.is_file():
        raise FileNotFoundError(
            f"Validation dataset not found: {validation_path}"
        )

    # --------------------------------------------------------
    # Tokenizer
    # --------------------------------------------------------

    tokenizer = DNAKmerTokenizer(
        k=model_config.kmer_size,
        stride=model_config.stride,
    )

    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError(
            "Tokenizer vocabulary does not match model config."
        )

    # --------------------------------------------------------
    # Dataset
    # --------------------------------------------------------

    print("\nLoading datasets...")

    train_dataset = DNAMaskedDataset(
        jsonl_path=train_path,
        tokenizer=tokenizer,
        max_length=train_config.max_length,
        mask_probability=train_config.mask_probability,
        mean_span_length=train_config.mean_span_length,
        overlap_guard=True,
        min_window_tokens=train_config.min_window_tokens,
        seed=train_config.seed,
    )

    validation_dataset = DNAMaskedDataset(
        jsonl_path=validation_path,
        tokenizer=tokenizer,
        max_length=train_config.max_length,
        mask_probability=train_config.mask_probability,
        mean_span_length=train_config.mean_span_length,
        overlap_guard=True,
        min_window_tokens=train_config.min_window_tokens,
        seed=train_config.seed + 1,
    )

    print(
        f"Train windows: {len(train_dataset):,}"
    )

    print(
        f"Validation windows: {len(validation_dataset):,}"
    )

    # --------------------------------------------------------
    # DataLoaders
    # --------------------------------------------------------

    train_loader = create_dna_dataloader(
        dataset=train_dataset,
        batch_size=train_config.batch_size,
        shuffle=True,
        num_workers=train_config.num_workers,
        pin_memory=(
            train_config.pin_memory
            and device.type == "cuda"
        ),
        seed=train_config.seed,
    )

    validation_loader = create_dna_dataloader(
        dataset=validation_dataset,
        batch_size=train_config.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(
            train_config.pin_memory
            and device.type == "cuda"
        ),
        seed=train_config.seed + 1,
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print("\nInitializing model...")

    model = DNATransformer(
        model_config
    ).to(device)

    print(
        "Model parameters: "
        f"{model.count_parameters():,}"
    )

    print(
        "Trainable parameters: "
        f"{model.count_parameters(trainable_only=True):,}"
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        betas=train_config.betas,
        eps=train_config.eps,
        weight_decay=train_config.weight_decay,
        foreach=False,
    )

    scheduler = create_scheduler(
        optimizer,
        warmup_steps=train_config.warmup_steps,
        max_steps=train_config.max_steps,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_scaler,
    )

    # --------------------------------------------------------
    # Resume
    # --------------------------------------------------------

    global_step = 0

    best_val_loss = float("inf")

    if args.resume is not None:

        if args.resume == "auto":
            resume_path = latest_path
        else:
            resume_path = Path(args.resume)

        print(
            f"\nResuming from: {resume_path}"
        )

        global_step, best_val_loss = load_checkpoint(
            resume_path,
            model,
            optimizer,
            scheduler,
            scaler,
            device,
        )

        print(
            f"Resumed optimizer step: {global_step}"
        )

        print(
            f"Best validation loss: {best_val_loss:.6f}"
        )

    # --------------------------------------------------------
    # Initialize log
    # --------------------------------------------------------

    initialize_training_log(
        path=log_path,
        resume=args.resume is not None,
    )

    # --------------------------------------------------------
    # Initial state
    # --------------------------------------------------------

    if global_step >= train_config.max_steps:

        print(
            "Checkpoint has already reached max_steps. "
            "Increase --max-steps to continue."
        )

        train_dataset.close()
        validation_dataset.close()

        return 0

    model.train()

    optimizer.zero_grad(
        set_to_none=True
    )

    train_iterator = iter(train_loader)

    epoch = 0

    micro_batches = 0

    accumulated_loss = 0.0

    accumulated_targets = 0

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    print("\nStarting training...")

    try:

        while global_step < train_config.max_steps:

            try:
                batch = next(train_iterator)

            except StopIteration:

                epoch += 1

                train_dataset.set_epoch(epoch)

                train_iterator = iter(train_loader)

                try:
                    batch = next(train_iterator)
                except StopIteration as exc:
                    raise RuntimeError(
                        "Training DataLoader is empty. "
                        "Check the training dataset."
                    ) from exc

            input_ids = batch["input_ids"].to(
                device,
                non_blocking=True,
            )

            attention_mask = batch["attention_mask"].to(
                device,
                non_blocking=True,
            )

            labels = batch["labels"].to(
                device,
                non_blocking=True,
            )

            target_count = int(
                labels.ne(-100).sum().item()
            )

            if target_count == 0:
                continue

            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ):

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )

                loss = outputs["loss"]

                scaled_loss = (
                    loss
                    / train_config.gradient_accumulation_steps
                )

            if not torch.isfinite(loss):

                optimizer.zero_grad(
                    set_to_none=True
                )

                micro_batches = 0
                accumulated_loss = 0.0
                accumulated_targets = 0

                print(
                    "[WARNING] Non-finite loss detected. "
                    "Skipping current accumulation."
                )

                continue

            if scaler.is_enabled():
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            micro_batches += 1

            accumulated_loss += (
                loss.detach().float().item()
                * target_count
            )

            accumulated_targets += target_count

            if (
                micro_batches
                < train_config.gradient_accumulation_steps
            ):
                continue

            # ------------------------------------------------
            # Optimizer update
            # ------------------------------------------------

            if scaler.is_enabled():
                scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                train_config.max_grad_norm,
            )

            # Record the LR actually used by this update.
            step_learning_rate = optimizer.param_groups[0]["lr"]

            if scaler.is_enabled():

                scaler.step(optimizer)

                scaler.update()

            else:

                optimizer.step()

            scheduler.step()

            optimizer.zero_grad(
                set_to_none=True
            )

            global_step += 1

            train_loss = (
                accumulated_loss / accumulated_targets
                if accumulated_targets
                else float("nan")
            )

            # ------------------------------------------------
            # Training log
            # ------------------------------------------------

            if (
                global_step % train_config.log_interval == 0
                or global_step == 1
                or global_step == train_config.max_steps
            ):

                print(
                    f"Step {global_step:6d}/"
                    f"{train_config.max_steps} | "
                    f"Epoch {epoch} | "
                    f"Train Loss {train_loss:.6f} | "
                    f"LR {step_learning_rate:.8g} | "
                    f"Targets {accumulated_targets:,}"
                )

                append_jsonl(
                    log_path,
                    {
                        "step": global_step,
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "learning_rate": step_learning_rate,
                        "target_tokens": accumulated_targets,
                    },
                )

            # ------------------------------------------------
            # Validation
            # ------------------------------------------------

            if (
                global_step % train_config.eval_interval == 0
                or global_step == train_config.max_steps
            ):

                val_metrics = evaluate(
                    model,
                    validation_loader,
                    device,
                    autocast_dtype,
                )

                val_loss = val_metrics["loss"]

                print(
                    f"[VALIDATION] Step {global_step} | "
                    f"Loss {val_loss:.6f} | "
                    f"Targets {int(val_metrics['target_tokens']):,} | "
                    f"Skipped {int(val_metrics['skipped_batches'])}"
                )

                append_jsonl(
                    log_path,
                    {
                        "step": global_step,
                        "validation_loss": (
                            val_loss
                            if math.isfinite(val_loss)
                            else None
                        ),
                        "validation_target_tokens": (
                            val_metrics["target_tokens"]
                        ),
                        "validation_batches": (
                            val_metrics["batches"]
                        ),
                        "validation_skipped_batches": (
                            val_metrics["skipped_batches"]
                        ),
                    },
                )

                if (
                    math.isfinite(val_loss)
                    and val_loss < best_val_loss
                ):

                    best_val_loss = val_loss

                    save_checkpoint(
                        best_path,
                        model,
                        optimizer,
                        scheduler,
                        scaler,
                        model_config,
                        train_config,
                        global_step,
                        best_val_loss,
                    )

                    print(
                        f"[BEST] Saved best checkpoint: {best_path}"
                    )

                model.train()

            # ------------------------------------------------
            # Latest checkpoint
            # ------------------------------------------------

            if (
                global_step % train_config.save_interval == 0
                or global_step == train_config.max_steps
            ):

                save_checkpoint(
                    latest_path,
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    model_config,
                    train_config,
                    global_step,
                    best_val_loss,
                )

                print(
                    f"[CHECKPOINT] Saved: {latest_path}"
                )

            # ------------------------------------------------
            # Reset accumulation counters
            # ------------------------------------------------

            micro_batches = 0
            accumulated_loss = 0.0
            accumulated_targets = 0

    finally:

        train_dataset.close()

        validation_dataset.close()

    # --------------------------------------------------------
    # Training summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("DNA MLM TRAINING COMPLETE")
    print("=" * 70)

    print(
        f"Optimizer steps: {global_step}"
    )

    print(
        f"Best validation loss: {best_val_loss:.6f}"
    )

    print(
        f"Latest checkpoint: {latest_path}"
    )

    print(
        f"Best checkpoint: {best_path}"
    )

    print(
        f"Training log: {log_path}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())