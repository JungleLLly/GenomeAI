from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from genome_models.rna.config import RNAConfig, RNATrainingConfig
from genome_models.rna.dataset import RNAKmerTokenizer, RNAMaskedDataset, create_rna_dataloader
from genome_models.rna.model import RNATransformer
from genome_training.checkpoint import (
    CHECKPOINT_FORMAT,
    CheckpointCompatibilityError,
    CheckpointManager,
)
from genome_training.logging import TrainingEventLogger
from genome_training.state import TrainingState


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GenomeAI RNA transcript Transformer with MLM.")
    parser.add_argument("--resume", nargs="?", const="auto", default=None)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"))
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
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


def select_precision(requested: str, device: torch.device) -> tuple[torch.dtype | None, bool]:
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


def resolve_warmup_steps(max_steps: int, ratio: float, explicit: int | None) -> int:
    if explicit is not None:
        if not 0 <= explicit < max_steps:
            raise ValueError("warmup-steps must be in [0, max_steps).")
        return explicit
    if not 0.0 <= ratio < 1.0:
        raise ValueError("warmup-ratio must be in [0, 1).")
    return min(max_steps - 1, int(max_steps * ratio))


def evaluate(model, loader, device, autocast_dtype) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    target_count = 0
    batches = 0
    skipped = 0
    with torch.inference_mode():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = int(labels.ne(-100).sum().item())
            if targets == 0:
                skipped += 1
                continue
            with torch.autocast(
                device_type=device.type, dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ):
                output = model(input_ids, attention_mask, labels)
            loss = output["loss"]
            if not torch.isfinite(loss):
                skipped += 1
                continue
            loss_sum += float(loss.float().item()) * targets
            target_count += targets
            batches += 1
    return {
        "loss": loss_sum / target_count if target_count else float("nan"),
        "target_tokens": float(target_count),
        "batches": float(batches),
        "skipped_batches": float(skipped),
    }


def save_checkpoint(manager, path, model, optimizer, scheduler, scaler,
                    model_config, training_config, state) -> None:
    manager.save(
        model=model,
        state=state,
        model_config=model_config.to_dict(),
        training_config=training_config.to_dict(),
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        extra={"legacy_model_type": "rna_transcript_mlm"},
        path=path,
    )


def load_legacy_checkpoint(path, model, optimizer, scheduler, scaler, device):
    """Load a checkpoint written by the pre-unification RNA MLM trainer."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or checkpoint.get("model_type") != "rna_transcript_mlm":
        raise CheckpointCompatibilityError(f"Unsupported legacy RNA checkpoint: {path}")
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
    best = float(checkpoint.get("best_validation_loss", float("inf")))
    state = TrainingState(
        modality="rna",
        global_step=int(checkpoint.get("completed_step", 0)),
        best_metric=best if math.isfinite(best) else None,
    )
    return state, best


def load_checkpoint(path, manager, model, optimizer, scheduler, scaler, device, model_config):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and checkpoint.get("format") == CHECKPOINT_FORMAT:
        state, _ = manager.load(
            path, model=model, device=device, optimizer=optimizer,
            scheduler=scheduler, scaler=scaler,
            expected_model_config=model_config.to_dict(),
        )
        best = float(state.best_metric) if state.best_metric is not None else float("inf")
        return state, best
    return load_legacy_checkpoint(path, model, optimizer, scheduler, scaler, device)


def main() -> int:
    args = parse_args()
    model_config = RNAConfig()
    training_config = RNATrainingConfig()
    for arg_name, config_name in (
        ("max_steps", "max_steps"), ("batch_size", "batch_size"),
        ("precision", "precision"), ("output_dir", "output_dir"),
        ("train_path", "train_path"), ("validation_path", "validation_path"),
        ("eval_interval", "eval_interval"), ("save_interval", "save_interval"),
    ):
        value = getattr(args, arg_name)
        if value is not None:
            setattr(training_config, config_name, value)
    training_config.warmup_steps = resolve_warmup_steps(
        training_config.max_steps, args.warmup_ratio, args.warmup_steps
    )
    training_config.max_length = model_config.max_length
    training_config.__post_init__()

    set_seed(training_config.seed)
    device = get_device(args.device)
    autocast_dtype, use_scaler = select_precision(training_config.precision, device)
    tokenizer = RNAKmerTokenizer(k=model_config.kmer_size, stride=model_config.stride)
    train_dataset = RNAMaskedDataset(
        training_config.train_path, tokenizer=tokenizer,
        max_length=training_config.max_length,
        mask_probability=training_config.mask_probability,
        mean_span_length=training_config.mean_span_length,
        min_window_tokens=training_config.min_window_tokens,
        seed=training_config.seed,
    )
    validation_dataset = RNAMaskedDataset(
        training_config.validation_path, tokenizer=tokenizer,
        max_length=training_config.max_length,
        mask_probability=training_config.mask_probability,
        mean_span_length=training_config.mean_span_length,
        min_window_tokens=training_config.min_window_tokens,
        seed=training_config.seed,
    )
    train_loader = create_rna_dataloader(
        train_dataset, batch_size=training_config.batch_size, shuffle=True,
        num_workers=training_config.num_workers, pin_memory=training_config.pin_memory,
        seed=training_config.seed,
    )
    validation_loader = create_rna_dataloader(
        validation_dataset, batch_size=training_config.batch_size, shuffle=False,
        num_workers=training_config.num_workers, pin_memory=training_config.pin_memory,
        seed=training_config.seed,
    )
    model = RNATransformer(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=training_config.learning_rate,
        betas=training_config.betas, eps=training_config.eps,
        weight_decay=training_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: (
            min(1.0, (step + 1) / max(1, training_config.warmup_steps))
            if step < training_config.warmup_steps
            else 0.5 * (1.0 + math.cos(
                math.pi * (step - training_config.warmup_steps)
                / max(1, training_config.max_steps - training_config.warmup_steps)
            ))
        ),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    output_dir = Path(training_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manager = CheckpointManager(output_dir, modality="rna")
    latest_path, best_path = manager.latest_path, manager.best_path
    log_path = output_dir / "training_log.jsonl"
    state = TrainingState(modality="rna")
    best_loss = float("inf")
    if args.resume:
        resume_path = latest_path if args.resume == "auto" else Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
        state, best_loss = load_checkpoint(
            resume_path, manager, model, optimizer, scheduler, scaler, device, model_config
        )
        print(f"Resumed RNA training at step {state.global_step} from {resume_path}")
    global_step = state.global_step
    event_logger = TrainingEventLogger(log_path, modality="rna", resume=bool(args.resume))

    print(
        f"RNA MLM | Device: {device} | Precision: {autocast_dtype or 'FP32'} | "
        f"Train windows: {len(train_dataset):,} | Validation windows: {len(validation_dataset):,}"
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
                labels = batch["labels"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                targets = int(labels.ne(-100).sum().item())
                if targets == 0:
                    continue
                with torch.autocast(
                    device_type=device.type, dtype=autocast_dtype,
                    enabled=autocast_dtype is not None,
                ):
                    output = model(input_ids, attention_mask, labels)
                loss_value = output["loss"]
                if not torch.isfinite(loss_value):
                    state.skipped_updates += 1
                    event_logger.log(
                        "non_finite_loss", step=global_step,
                        metrics={"skipped_updates": state.skipped_updates},
                    )
                    optimizer.zero_grad(set_to_none=True)
                    micro_batches = accumulated_loss = accumulated_targets = 0
                    continue
                loss = loss_value / training_config.gradient_accumulation_steps
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                micro_batches += 1
                accumulated_loss += float(loss_value.detach().float().item()) * targets
                accumulated_targets += targets
                if micro_batches < training_config.gradient_accumulation_steps:
                    continue

                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), training_config.max_grad_norm)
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
                    accumulated_loss = accumulated_targets = 0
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
                accumulated_loss = accumulated_targets = 0
                if global_step == 1 or global_step % training_config.log_interval == 0:
                    lr = optimizer.param_groups[0]["lr"]
                    event_logger.log(
                        "train_step", step=global_step,
                        metrics={"train_loss": train_loss, "learning_rate": lr},
                    )
                    print(f"Step {global_step}/{training_config.max_steps} | Train Loss {train_loss:.6f} | LR {lr:.3e}")

                if global_step % training_config.eval_interval == 0 or global_step == training_config.max_steps:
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
                    )
                    print(f"[VALIDATION] Step {global_step} | Loss {val_loss:.6f} | Targets {int(metrics['target_tokens']):,}")
                    if math.isfinite(val_loss) and val_loss < best_loss:
                        best_loss = val_loss
                        state.best_metric = best_loss
                        save_checkpoint(manager, best_path, model, optimizer, scheduler, scaler,
                                        model_config, training_config, state)
                    model.train()

                if global_step % training_config.save_interval == 0 or global_step == training_config.max_steps:
                    state.best_metric = best_loss if math.isfinite(best_loss) else None
                    save_checkpoint(manager, latest_path, model, optimizer, scheduler, scaler,
                                    model_config, training_config, state)
                if global_step >= training_config.max_steps:
                    break
            epoch += 1
            state.epoch = epoch
    finally:
        train_dataset.close()
        validation_dataset.close()

    print(f"RNA MLM complete: step={global_step}, best_validation_loss={best_loss:.6f}, output={output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
