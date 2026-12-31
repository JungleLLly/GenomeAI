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

from genome_models.rna.config import RNAConfig, RNATrainingConfig
from genome_models.rna.dataset import (
    RNAKmerTokenizer,
    RNAMaskedDataset,
    create_rna_dataloader,
)
from genome_models.rna.model import RNATransformer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train GenomeGPT RNA/Transcript Transformer with MLM."
    )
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


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def resolve_warmup_steps(
    max_steps: int,
    ratio: float,
    explicit: int | None,
) -> int:
    if explicit is not None:
        if explicit < 0 or explicit >= max_steps:
            raise ValueError("warmup-steps must be in [0, max_steps)")
        return explicit
    if not 0.0 <= ratio < 1.0:
        raise ValueError("warmup-ratio must be in [0, 1)")
    return min(max_steps - 1, int(max_steps * ratio))


def evaluate(
    model: RNATransformer,
    loader,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> dict[str, float]:
    model.eval()
    loss_sum = 0.0
    target_count = 0
    batch_count = 0
    skipped = 0
    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            targets = labels.ne(-100).sum().item()
            if targets == 0:
                skipped += 1
                continue
            with torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
                enabled=autocast_dtype is not None,
            ):
                output = model(input_ids, attention_mask, labels)
            if not torch.isfinite(output["loss"]):
                skipped += 1
                continue
            loss_sum += float(output["loss"].detach().float().item()) * targets
            target_count += targets
            batch_count += 1
    loss = loss_sum / target_count if target_count else float("nan")
    return {
        "loss": loss,
        "target_tokens": float(target_count),
        "batches": float(batch_count),
        "skipped_batches": float(skipped),
    }


def save_checkpoint(
    path: Path,
    model: RNATransformer,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    model_config: RNAConfig,
    train_config: RNATrainingConfig,
    step: int,
    best_loss: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_type": "rna_transcript_mlm",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "model_config": model_config.to_dict(),
            "training_config": train_config.to_dict(),
            "completed_step": step,
            "best_validation_loss": best_loss,
        },
        path,
    )


def load_checkpoint(
    path: Path,
    model: RNATransformer,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    device: torch.device,
) -> tuple[int, float]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if checkpoint.get("scaler_state_dict"):
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
    step = int(checkpoint.get("completed_step", 0))
    best = float(checkpoint.get("best_validation_loss", float("inf")))
    return step, best


def main() -> int:
    args = parse_args()
    model_config = RNAConfig()
    train_config = RNATrainingConfig()

    if args.max_steps is not None:
        train_config.max_steps = args.max_steps
    if args.batch_size is not None:
        train_config.batch_size = args.batch_size
    if args.precision is not None:
        train_config.precision = args.precision
    if args.output_dir is not None:
        train_config.output_dir = args.output_dir
    if args.train_path is not None:
        train_config.train_path = args.train_path
    if args.validation_path is not None:
        train_config.validation_path = args.validation_path
    if args.eval_interval is not None:
        train_config.eval_interval = args.eval_interval
    if args.save_interval is not None:
        train_config.save_interval = args.save_interval

    train_config.warmup_steps = resolve_warmup_steps(
        train_config.max_steps,
        args.warmup_ratio,
        args.warmup_steps,
    )
    train_config.max_length = model_config.max_length
    train_config.__post_init__()

    set_seed(train_config.seed)
    device = get_device(args.device)
    autocast_dtype, use_scaler = select_precision(
        train_config.precision,
        device,
    )
    tokenizer = RNAKmerTokenizer(
        k=model_config.kmer_size,
        stride=model_config.stride,
    )
    train_dataset = RNAMaskedDataset(
        train_config.train_path,
        tokenizer=tokenizer,
        max_length=train_config.max_length,
        mask_probability=train_config.mask_probability,
        mean_span_length=train_config.mean_span_length,
        min_window_tokens=train_config.min_window_tokens,
        seed=train_config.seed,
    )
    validation_dataset = RNAMaskedDataset(
        train_config.validation_path,
        tokenizer=tokenizer,
        max_length=train_config.max_length,
        mask_probability=train_config.mask_probability,
        mean_span_length=train_config.mean_span_length,
        min_window_tokens=train_config.min_window_tokens,
        seed=train_config.seed,
    )
    train_loader = create_rna_dataloader(
        train_dataset,
        batch_size=train_config.batch_size,
        shuffle=True,
        num_workers=train_config.num_workers,
        pin_memory=train_config.pin_memory,
        seed=train_config.seed,
    )
    validation_loader = create_rna_dataloader(
        validation_dataset,
        batch_size=train_config.batch_size,
        shuffle=False,
        num_workers=train_config.num_workers,
        pin_memory=train_config.pin_memory,
        seed=train_config.seed,
    )

    model = RNATransformer(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        betas=train_config.betas,
        eps=train_config.eps,
        weight_decay=train_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: (
            min(1.0, (step + 1) / max(1, train_config.warmup_steps))
            if step < train_config.warmup_steps
            else 0.5 * (
                1.0
                + math.cos(
                    math.pi
                    * (step - train_config.warmup_steps)
                    / max(1, train_config.max_steps - train_config.warmup_steps)
                )
            )
        ),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)
    print(
        f"Device: {device} | Precision: "
        f"{autocast_dtype if autocast_dtype else 'FP32'}"
    )

    output_dir = Path(train_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    latest_path = output_dir / "latest.pt"
    best_path = output_dir / "best.pt"
    log_path = output_dir / "training_log.jsonl"

    global_step = 0
    best_loss = float("inf")
    if args.resume:
        resume_path = (
            latest_path
            if args.resume == "auto"
            else Path(args.resume)
        )
        if not resume_path.exists():
            raise FileNotFoundError(resume_path)
        global_step, best_loss = load_checkpoint(
            resume_path,
            model,
            optimizer,
            scheduler,
            scaler,
            device,
        )
        print(f"Resumed RNA training from {resume_path} at step {global_step}")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    epoch = 0
    micro_batches = 0
    accumulated_loss = 0.0
    accumulated_targets = 0

    try:
        while global_step < train_config.max_steps:
            train_dataset.set_epoch(epoch)
            for batch in train_loader:
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                targets = labels.ne(-100).sum().item()
                if targets == 0:
                    continue
                with torch.autocast(
                    device_type=device.type,
                    dtype=autocast_dtype,
                    enabled=autocast_dtype is not None,
                ):
                    output = model(input_ids, attention_mask, labels)
                loss = output["loss"] / train_config.gradient_accumulation_steps
                if scaler.is_enabled():
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                micro_batches += 1
                accumulated_loss += float(output["loss"].detach().float().item()) * targets
                accumulated_targets += targets

                if micro_batches < train_config.gradient_accumulation_steps:
                    continue

                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_config.max_grad_norm)
                if scaler.is_enabled():
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                micro_batches = 0

                train_loss = accumulated_loss / max(1, accumulated_targets)
                accumulated_loss = 0.0
                accumulated_targets = 0
                if global_step == 1 or global_step % train_config.log_interval == 0:
                    lr = optimizer.param_groups[0]["lr"]
                    print(
                        f"Step {global_step}/{train_config.max_steps} "
                        f"| Train Loss {train_loss:.6f} | LR {lr:.8g}"
                    )
                    append_jsonl(
                        log_path,
                        {"step": global_step, "train_loss": train_loss, "learning_rate": lr},
                    )

                if (
                    global_step % train_config.eval_interval == 0
                    or global_step == train_config.max_steps
                ):
                    metrics = evaluate(
                        model,
                        validation_loader,
                        device,
                        autocast_dtype,
                    )
                    val_loss = metrics["loss"]
                    print(
                        f"[VALIDATION] Step {global_step} | Loss {val_loss:.6f} "
                        f"| Targets {int(metrics['target_tokens'])}"
                    )
                    append_jsonl(
                        log_path,
                        {"step": global_step, "validation_loss": val_loss},
                    )
                    if math.isfinite(val_loss) and val_loss < best_loss:
                        best_loss = val_loss
                        save_checkpoint(
                            best_path,
                            model,
                            optimizer,
                            scheduler,
                            scaler,
                            model_config,
                            train_config,
                            global_step,
                            best_loss,
                        )
                    model.train()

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
                        best_loss,
                    )
                if global_step >= train_config.max_steps:
                    break
            epoch += 1
    finally:
        train_dataset.close()
        validation_dataset.close()

    print("=" * 70)
    print("RNA MLM TRAINING COMPLETE")
    print(f"Optimizer steps: {global_step}")
    print(f"Best validation loss: {best_loss:.6f}")
    print(f"Latest checkpoint: {latest_path}")
    print(f"Best checkpoint: {best_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
