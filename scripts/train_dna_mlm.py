from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from genome_models.dna.config import DNAConfig, DNATrainingConfig
from genome_models.dna.dataset import (
    DNAKmerTokenizer,
    DNAMaskedDataset,
    create_dna_dataloader,
)
from genome_models.dna.model import DNATransformer
from genome_training.checkpoint import (
    CHECKPOINT_FORMAT,
    CheckpointCompatibilityError,
    CheckpointManager,
)
from genome_training.logging import TrainingEventLogger
from genome_training.state import TrainingState


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train GenomeAI DNA Transformer with masked language modeling."
    )
    parser.add_argument("--resume", nargs="?", const="auto", default=None)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--output-dir")
    parser.add_argument("--warmup-ratio", type=float, default=0.10)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--eval-interval", type=int)
    parser.add_argument("--save-interval", type=int)
    parser.add_argument("--train-path")
    parser.add_argument("--validation-path")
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
    return (torch.bfloat16, False) if bf16_supported else (torch.float16, True)


def resolve_warmup_steps(
    max_steps: int,
    warmup_ratio: float = 0.10,
    explicit_warmup_steps: int | None = None,
) -> int:
    if max_steps <= 0:
        raise ValueError("max_steps must be greater than zero.")
    if not 0.0 <= warmup_ratio <= 1.0:
        raise ValueError("warmup_ratio must be between 0 and 1.")
    if explicit_warmup_steps is not None:
        if not 0 <= explicit_warmup_steps < max_steps:
            raise ValueError("warmup_steps must be in [0, max_steps).")
        return explicit_warmup_steps
    if max_steps == 1 or warmup_ratio == 0:
        return 0
    return min(math.ceil(max_steps * warmup_ratio), max_steps - 1)


def create_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    max_steps: int,
):
    if max_steps <= 0 or not 0 <= warmup_steps < max_steps:
        raise ValueError("Require max_steps > 0 and 0 <= warmup_steps < max_steps.")

    def lr_lambda(current_step: int) -> float:
        if warmup_steps and current_step < warmup_steps:
            return float(current_step + 1) / float(warmup_steps)
        progress = (current_step - warmup_steps) / max(1, max_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def save_checkpoint(
    manager: CheckpointManager,
    path: Path,
    model: DNATransformer,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    model_config: DNAConfig,
    train_config: DNATrainingConfig,
    state: TrainingState,
) -> None:
    manager.save(
        model=model,
        state=state,
        model_config=model_config.to_dict(),
        training_config=train_config.to_dict(),
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        extra={"legacy_format": "dna_mlm_v1"},
        path=path,
    )


def load_legacy_checkpoint(
    path: Path,
    model: DNATransformer,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    device: torch.device,
) -> tuple[TrainingState, float]:
    """Load the pre-Phase-2 DNA checkpoint format."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    required = ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict")
    if not isinstance(checkpoint, dict) or any(k not in checkpoint for k in required):
        raise CheckpointCompatibilityError(f"Unsupported legacy DNA checkpoint: {path}")
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    scaler_state = checkpoint.get("scaler_state_dict")
    if scaler.is_enabled() and scaler_state is not None:
        scaler.load_state_dict(scaler_state)
    if checkpoint.get("torch_rng_state") is not None:
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
    if checkpoint.get("python_rng_state") is not None:
        random.setstate(checkpoint["python_rng_state"])
    if torch.cuda.is_available() and checkpoint.get("cuda_rng_state") is not None:
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng_state"])
    step = int(checkpoint.get("step", checkpoint.get("global_step", 0)))
    best = float(checkpoint.get("best_val_loss", float("inf")))
    state = TrainingState(
        modality="dna",
        global_step=step,
        best_metric=best if math.isfinite(best) else None,
    )
    return state, best


def load_checkpoint(
    path: Path,
    manager: CheckpointManager,
    model: DNATransformer,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: Any,
    device: torch.device,
    model_config: DNAConfig,
) -> tuple[TrainingState, float]:
    # Checkpoints are trusted local artifacts; both formats use pickle serialization.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and checkpoint.get("format") == CHECKPOINT_FORMAT:
        state, _ = manager.load(
            path,
            model=model,
            device=device,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            expected_model_config=model_config.to_dict(),
        )
        best = float(state.best_metric) if state.best_metric is not None else float("inf")
        return state, best
    return load_legacy_checkpoint(path, model, optimizer, scheduler, scaler, device)


@torch.no_grad()
def evaluate(
    model: DNATransformer,
    loader: DataLoader,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_targets = 0
    total_batches = 0
    skipped_batches = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        targets = int(labels.ne(-100).sum().item())
        if targets == 0:
            skipped_batches += 1
            continue
        with torch.autocast(
            device_type=device.type,
            dtype=autocast_dtype,
            enabled=autocast_dtype is not None,
        ):
            loss = model(input_ids, attention_mask, labels)["loss"]
        if not torch.isfinite(loss):
            skipped_batches += 1
            continue
        total_loss += float(loss.float().item()) * targets
        total_targets += targets
        total_batches += 1
    return {
        "loss": total_loss / total_targets if total_targets else float("nan"),
        "target_tokens": float(total_targets),
        "batches": float(total_batches),
        "skipped_batches": float(skipped_batches),
    }


def main() -> int:
    args = parse_args()
    model_config = DNAConfig()
    train_config = DNATrainingConfig()

    overrides = {
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "precision": args.precision,
        "output_dir": args.output_dir,
        "eval_interval": args.eval_interval,
        "save_interval": args.save_interval,
        "train_path": args.train_path,
        "validation_path": args.validation_path,
    }
    for key, value in overrides.items():
        if value is not None:
            setattr(train_config, key, value)

    train_config.max_length = model_config.max_length
    train_config.warmup_steps = resolve_warmup_steps(
        train_config.max_steps, args.warmup_ratio, args.warmup_steps
    )
    train_config.__post_init__()

    device = get_device(args.device)
    autocast_dtype, use_scaler = select_precision(train_config.precision, device)
    set_seed(train_config.seed)

    train_path = Path(train_config.train_path)
    validation_path = Path(train_config.validation_path)
    if not train_path.is_file():
        raise FileNotFoundError(f"Training dataset not found: {train_path}")
    if not validation_path.is_file():
        raise FileNotFoundError(f"Validation dataset not found: {validation_path}")

    output_dir = Path(train_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manager = CheckpointManager(output_dir, modality="dna")
    latest_path = manager.latest_path
    best_path = manager.best_path
    log_path = output_dir / "training_log.jsonl"

    tokenizer = DNAKmerTokenizer(k=model_config.kmer_size, stride=model_config.stride)
    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError("Tokenizer vocabulary does not match model config.")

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

    try:
        train_loader = create_dna_dataloader(
            train_dataset,
            batch_size=train_config.batch_size,
            shuffle=True,
            num_workers=train_config.num_workers,
            pin_memory=train_config.pin_memory and device.type == "cuda",
            seed=train_config.seed,
        )
        validation_loader = create_dna_dataloader(
            validation_dataset,
            batch_size=train_config.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=train_config.pin_memory and device.type == "cuda",
            seed=train_config.seed + 1,
        )

        model = DNATransformer(model_config).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=train_config.learning_rate,
            betas=train_config.betas,
            eps=train_config.eps,
            weight_decay=train_config.weight_decay,
            foreach=False,
        )
        scheduler = create_scheduler(
            optimizer, train_config.warmup_steps, train_config.max_steps
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        state = TrainingState(modality="dna")
        best_loss = float("inf")
        if args.resume is not None:
            resume_path = latest_path if args.resume == "auto" else Path(args.resume)
            if not resume_path.is_file():
                raise FileNotFoundError(f"Checkpoint not found: {resume_path}")
            state, best_loss = load_checkpoint(
                resume_path, manager, model, optimizer, scheduler, scaler,
                device, model_config,
            )
            print(f"Resumed DNA training at step {state.global_step} from {resume_path}")

        event_logger = TrainingEventLogger(
            log_path, modality="dna", resume=args.resume is not None
        )
        global_step = state.global_step
        if global_step >= train_config.max_steps:
            print("Checkpoint has already reached max_steps. Increase --max-steps to continue.")
            return 0

        model.train()
        optimizer.zero_grad(set_to_none=True)
        epoch = state.epoch
        # Reapply the saved epoch before constructing the iterator so the
        # deterministic MLM masking policy uses the resumed epoch seed.
        train_dataset.set_epoch(epoch)
        micro_batches = 0
        accumulated_loss = 0.0
        accumulated_targets = 0
        train_iterator = iter(train_loader)

        print(
            f"DNA MLM | Device: {device} | Precision: "
            f"{autocast_dtype if autocast_dtype else 'FP32'} | "
            f"Train windows: {len(train_dataset):,} | "
            f"Validation windows: {len(validation_dataset):,}"
        )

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
                    raise RuntimeError("Training DataLoader is empty.") from exc

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            targets = int(labels.ne(-100).sum().item())
            if targets == 0:
                continue

            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ):
                outputs = model(input_ids, attention_mask, labels)
                raw_loss = outputs["loss"]
                loss = raw_loss / train_config.gradient_accumulation_steps

            if not torch.isfinite(raw_loss):
                optimizer.zero_grad(set_to_none=True)
                micro_batches = 0
                accumulated_loss = 0.0
                accumulated_targets = 0
                event_logger.log(
                    "non_finite_loss_skipped", step=global_step,
                    metrics={"target_tokens": targets},
                )
                continue

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()

            micro_batches += 1
            accumulated_loss += float(raw_loss.detach().float().item()) * targets
            accumulated_targets += targets
            if micro_batches < train_config.gradient_accumulation_steps:
                continue

            if scaler.is_enabled():
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.max_grad_norm)
            step_lr = optimizer.param_groups[0]["lr"]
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
                    "optimizer_update_skipped", step=global_step,
                    metrics={"skipped_updates": state.skipped_updates},
                )
                continue

            scheduler.step()
            global_step += 1
            state.global_step = global_step
            state.epoch = epoch
            train_loss = accumulated_loss / max(1, accumulated_targets)

            if global_step == 1 or global_step % train_config.log_interval == 0:
                event_logger.log(
                    "train_step", step=global_step,
                    metrics={
                        "train_loss": train_loss,
                        "learning_rate": step_lr,
                        "target_tokens": accumulated_targets,
                    },
                    metadata={"epoch": epoch},
                )
                print(
                    f"Step {global_step}/{train_config.max_steps} | "
                    f"Epoch {epoch} | Train Loss {train_loss:.6f} | LR {step_lr:.3e}"
                )

            accumulated_loss = 0.0
            accumulated_targets = 0

            if global_step % train_config.eval_interval == 0 or global_step == train_config.max_steps:
                metrics = evaluate(model, validation_loader, device, autocast_dtype)
                val_loss = metrics["loss"]
                event_logger.log(
                    "validation", step=global_step,
                    metrics={
                        "validation_loss": val_loss,
                        "validation_target_tokens": metrics["target_tokens"],
                        "validation_batches": metrics["batches"],
                        "validation_skipped_batches": metrics["skipped_batches"],
                    },
                    metadata={"epoch": epoch},
                )
                print(
                    f"[VALIDATION] Step {global_step} | Loss {val_loss:.6f} | "
                    f"Targets {int(metrics['target_tokens']):,}"
                )
                if math.isfinite(val_loss) and val_loss < best_loss:
                    best_loss = val_loss
                    state.best_metric = best_loss
                    save_checkpoint(
                        manager, best_path, model, optimizer, scheduler, scaler,
                        model_config, train_config, state,
                    )
                model.train()

            if global_step % train_config.save_interval == 0 or global_step == train_config.max_steps:
                state.best_metric = best_loss if math.isfinite(best_loss) else None
                save_checkpoint(
                    manager, latest_path, model, optimizer, scheduler, scaler,
                    model_config, train_config, state,
                )
                print(f"[CHECKPOINT] Saved: {latest_path}")

        print(
            f"DNA MLM complete: step={global_step}, "
            f"best_validation_loss={best_loss:.6f}, output={output_dir}"
        )
        return 0
    finally:
        train_dataset.close()
        validation_dataset.close()


if __name__ == "__main__":
    raise SystemExit(main())
