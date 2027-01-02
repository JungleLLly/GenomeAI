from __future__ import annotations

import argparse
import hashlib
import math
import random
import sys
from array import array
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
# The repository has both a src-layout package and a root-level package.
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from genomegpt.model import BioTextGPT
from genomegpt.data import TokenBlockDataset
from genome_training.checkpoint import CHECKPOINT_FORMAT, CheckpointCompatibilityError, CheckpointManager
from genome_training.logging import TrainingEventLogger
from genome_training.state import TrainingState


def mean_metric(total: float, count: int, metric_name: str = "metric") -> float:
    """Return the arithmetic mean for an explicitly counted metric window."""
    if count < 1:
        raise ValueError(f"{metric_name} count must be positive.")
    return total / count


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1_048_576), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_unified_training_checkpoint(
    manager: CheckpointManager,
    path: Path,
    step: int,
    schedule_total_steps: int,
    model,
    optimizer,
    scaler,
    model_config,
    tokenizer_path: Path,
    tokenizer_sha256: str,
    config,
    state: TrainingState,
):
    state.global_step = step
    manager.save(
        model=model,
        state=state,
        model_config=model_config,
        training_config=config.get("training", {}),
        optimizer=optimizer,
        scaler=scaler,
        extra={
            "schedule_total_steps": schedule_total_steps,
            "tokenizer_path": str(tokenizer_path),
            "tokenizer_sha256": tokenizer_sha256,
            "config": config,
        },
        path=path,
    )


def _load_unified_training_checkpoint(
    path: Path,
    manager: CheckpointManager,
    model,
    optimizer,
    scaler,
    model_config,
    tokenizer_path: Path,
    tokenizer_sha256: str,
    target_steps: int,
    device: torch.device,
):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise CheckpointCompatibilityError("Checkpoint must contain a training-state dictionary")

    if checkpoint.get("format") == CHECKPOINT_FORMAT:
        state, metadata = manager.load(
            path,
            model=model,
            device=device,
            optimizer=optimizer,
            scaler=scaler,
            expected_model_config=model_config,
        )
        extra = metadata.get("extra", {})
        saved_tokenizer_hash = extra.get("tokenizer_sha256")
        if saved_tokenizer_hash is not None and saved_tokenizer_hash != tokenizer_sha256:
            raise CheckpointCompatibilityError("Checkpoint tokenizer does not match the supplied tokenizer")
        if saved_tokenizer_hash is None:
            saved_tokenizer_path = extra.get("tokenizer_path")
            if not saved_tokenizer_path or Path(saved_tokenizer_path).resolve() != tokenizer_path.resolve():
                raise CheckpointCompatibilityError(
                    "Checkpoint has no tokenizer hash; resume with the exact tokenizer file path."
                )
        schedule_total_steps = extra.get("schedule_total_steps")
        if not isinstance(schedule_total_steps, int) or schedule_total_steps < 1:
            raise CheckpointCompatibilityError("Checkpoint has no valid learning-rate schedule length")
        step = state.global_step
    else:
        # Backward compatibility with the original BioTextGPT checkpoint format.
        required = ("step", "model", "optimizer", "model_config")
        missing = [key for key in required if key not in checkpoint]
        if missing:
            raise CheckpointCompatibilityError(
                f"Unsupported legacy BioTextGPT checkpoint; missing: {', '.join(missing)}"
            )
        if checkpoint["model_config"] != model_config:
            raise CheckpointCompatibilityError("Checkpoint model configuration does not match the current configuration")
        saved_tokenizer_hash = checkpoint.get("tokenizer_sha256")
        if saved_tokenizer_hash is not None:
            if saved_tokenizer_hash != tokenizer_sha256:
                raise CheckpointCompatibilityError("Checkpoint tokenizer does not match the supplied tokenizer")
        elif Path(checkpoint.get("tokenizer_path", "")).resolve() != tokenizer_path.resolve():
            raise CheckpointCompatibilityError(
                "Legacy checkpoint has no tokenizer hash; resume with the exact tokenizer file path."
            )
        step = checkpoint["step"]
        if not isinstance(step, int) or step < 0:
            raise CheckpointCompatibilityError(f"Checkpoint has an invalid training step: {step!r}")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scaler_state = checkpoint.get("scaler")
        if scaler.is_enabled() and scaler_state:
            scaler.load_state_dict(scaler_state)
        rng_state = checkpoint.get("rng_state", {})
        if rng_state.get("python") is not None:
            random.setstate(rng_state["python"])
        if rng_state.get("torch") is not None:
            torch.set_rng_state(rng_state["torch"].cpu())
        if torch.cuda.is_available() and rng_state.get("cuda") is not None:
            torch.cuda.set_rng_state(rng_state["cuda"].cpu())
        saved_config = checkpoint.get("config", {})
        schedule_total_steps = checkpoint.get("schedule_total_steps", saved_config.get("training", {}).get("max_steps"))
        if not isinstance(schedule_total_steps, int) or schedule_total_steps < 1:
            raise CheckpointCompatibilityError("Legacy checkpoint has no valid learning-rate schedule length")
        state = TrainingState(modality="text", global_step=step)

    if target_steps <= step:
        raise SystemExit(
            f"Target max steps ({target_steps}) must be greater than the checkpoint step ({step})."
        )
    return step, schedule_total_steps, state


def save_training_checkpoint(*args, **kwargs):
    """Save a BioTextGPT checkpoint while preserving the pre-V3 helper API.

    New callers pass CheckpointManager as the first positional argument and
    TrainingState as the final argument. Legacy callers pass the original
    (path, step, schedule_total_steps, ...) argument sequence.
    """
    if args and isinstance(args[0], CheckpointManager):
        return _save_unified_training_checkpoint(*args, **kwargs)

    if len(args) == 10 and not kwargs:
        (
            path, step, schedule_total_steps, model, optimizer, scaler,
            model_config, tokenizer_path, tokenizer_sha256, config,
        ) = args
    else:
        names = (
            "path", "step", "schedule_total_steps", "model", "optimizer",
            "scaler", "model_config", "tokenizer_path", "tokenizer_sha256", "config",
        )
        values = dict(zip(names, args))
        values.update(kwargs)
        missing = [name for name in names if name not in values]
        if missing:
            raise TypeError(f"Missing checkpoint arguments: {', '.join(missing)}")
        (
            path, step, schedule_total_steps, model, optimizer, scaler,
            model_config, tokenizer_path, tokenizer_sha256, config,
        ) = (values[name] for name in names)

    path = Path(path)
    manager = CheckpointManager(path.parent, modality="text")
    state = TrainingState(modality="text", global_step=step)
    return _save_unified_training_checkpoint(
        manager, path, step, schedule_total_steps, model, optimizer, scaler,
        model_config, Path(tokenizer_path), tokenizer_sha256, config, state,
    )


def load_training_checkpoint(*args, **kwargs):
    """Load a checkpoint and retain the original two-value return contract."""
    if len(args) >= 2 and isinstance(args[1], CheckpointManager):
        return _load_unified_training_checkpoint(*args, **kwargs)

    names = (
        "path", "model", "optimizer", "scaler", "model_config",
        "tokenizer_path", "tokenizer_sha256", "target_steps",
    )
    values = dict(zip(names, args))
    values.update(kwargs)
    missing = [name for name in names if name not in values]
    if missing:
        raise TypeError(f"Missing checkpoint arguments: {', '.join(missing)}")
    path = Path(values["path"])
    manager = CheckpointManager(path.parent, modality="text")
    model = values["model"]
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    step, schedule_total_steps, _state = _load_unified_training_checkpoint(
        path,
        manager,
        model,
        values["optimizer"],
        values["scaler"],
        values["model_config"],
        Path(values["tokenizer_path"]),
        values["tokenizer_sha256"],
        values["target_steps"],
        device,
    )
    return step, schedule_total_steps


def tokenize_corpus(tokenizer: Tokenizer, path: Path, batch_chars: int = 1_048_576) -> torch.Tensor:
    if batch_chars < 1:
        raise ValueError("batch_chars must be positive")

    token_buffer = array("q")
    documents = []
    document_parts = []
    document_chars = 0
    buffered_chars = 0

    def encode_documents():
        for encoding in tokenizer.encode_batch(documents):
            token_buffer.extend(encoding.ids)
        documents.clear()

    with path.open(encoding="utf-8") as corpus:
        for line in corpus:
            if line.strip():
                document_parts.append(line)
                document_chars += len(line)
            elif document_parts:
                document_parts.append(line)
                documents.append("".join(document_parts))
                buffered_chars += document_chars + len(line)
                document_parts.clear()
                document_chars = 0
                if buffered_chars >= batch_chars:
                    encode_documents()
                    buffered_chars = 0

    if document_parts:
        documents.append("".join(document_parts))
    if documents:
        encode_documents()

    if token_buffer.itemsize != torch.empty((), dtype=torch.long).element_size():
        raise RuntimeError("Packed token storage does not match torch.long size")
    if not token_buffer:
        return torch.empty(0, dtype=torch.long)
    return torch.frombuffer(token_buffer, dtype=torch.long)


def optimizer_step_with_cpu_offload(model, optimizer, scaler=None):
    parameters = [parameter for parameter in model.parameters() if parameter.grad is not None]
    if not parameters:
        raise RuntimeError("Cannot update the optimizer because no gradients were produced")

    device = parameters[0].device
    if device.type != "cuda":
        if scaler is None:
            optimizer.step()
        else:
            scaler.step(optimizer)
            scaler.update()
        return

    try:
        for parameter in parameters:
            gradient = parameter.grad.to("cpu")
            parameter.data = parameter.data.to("cpu")
            parameter.grad = gradient

        if scaler is None:
            optimizer.step()
        else:
            scaler.step(optimizer)
            scaler.update()
    finally:
        for parameter in parameters:
            if parameter.device.type == "cpu":
                parameter.data = parameter.data.to(device)
            parameter.grad = None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/biotextgpt.yaml")
    p.add_argument("--corpus", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--validation-corpus", default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        metavar="CHECKPOINT",
        help="Resume from CHECKPOINT; omit the value to use the configured output checkpoint",
    )
    args = p.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    set_seed(config.get("seed", 42))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    tok = Tokenizer.from_file(args.tokenizer)
    tokenizer_path = Path(args.tokenizer).resolve()
    tokenizer_sha256 = sha256_file(tokenizer_path)
    token_ids = tokenize_corpus(tok, Path(args.corpus))
    if len(token_ids) < 1000:
        raise SystemExit(
            f"Only {len(token_ids)} tokens. Collect/prepare more text or lower the "
            "minimum corpus threshold for a pipeline smoke test."
        )

    model_cfg = config["model"]
    model_cfg["vocab_size"] = tok.get_vocab_size()
    train_cfg = config["training"]

    block_size = model_cfg["max_seq_len"]
    train_set = TokenBlockDataset(token_ids, block_size)
    del token_ids

    if args.validation_corpus:
        val_ids = tokenize_corpus(tok, Path(args.validation_corpus))
        val_set = TokenBlockDataset(val_ids, block_size)
        del val_ids
    else:
        # Fallback only for quick smoke tests. Prefer a document-level validation file.
        split_at = int(len(train_set.tokens) * 0.95)
        token_ids = train_set.tokens
        train_set = TokenBlockDataset(token_ids[:split_at], block_size)
        val_set = TokenBlockDataset(token_ids[split_at:], block_size)
        del token_ids

    if len(train_set) < 1 or len(val_set) < 1:
        raise SystemExit("Not enough token blocks in train or validation corpus.")

    loader = DataLoader(
        train_set,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg.get("num_workers", 0),
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    model = BioTextGPT(
        **model_cfg,
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", True),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        betas=tuple(train_cfg["betas"]),
        weight_decay=train_cfg["weight_decay"],
        foreach=False,
    )

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    use_fp16 = device.type == "cuda" and not use_bf16
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_amp = device.type == "cuda"

    total_steps = args.max_steps if args.max_steps is not None else train_cfg["max_steps"]
    if total_steps < 1:
        raise SystemExit("--max-steps must be positive.")
    accum = train_cfg["gradient_accumulation_steps"]
    grad_clip = train_cfg["grad_clip"]
    log_interval = train_cfg["log_interval"]
    checkpoint_dir = Path(config["output"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    manager = CheckpointManager(checkpoint_dir, modality="text")
    event_logger = TrainingEventLogger(checkpoint_dir / "training_log.jsonl", modality="text", resume=args.resume is not None)
    training_state = TrainingState(modality="text")
    step = 0
    schedule_total_steps = total_steps
    if args.resume is not None:
        resume_path = (
            checkpoint_dir / "biotextgpt.pt"
            if args.resume == "auto"
            else Path(args.resume)
        )
        step, schedule_total_steps, training_state = load_training_checkpoint(
            resume_path,
            manager,
            model,
            optimizer,
            scaler,
            model_cfg,
            tokenizer_path,
            tokenizer_sha256,
            total_steps,
            device,
        )
        print(f"Resumed checkpoint: {resume_path} (step={step})")

    def evaluate():
        model.eval()
        losses = []
        with torch.no_grad():
            for i, (x, y) in enumerate(val_loader):
                if i >= 20:
                    break
                x, y = x.to(device), y.to(device)
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=use_amp,
                ):
                    _, loss = model(x, y)
                if loss is not None:
                    losses.append(float(loss.item()))
        model.train()
        return sum(losses) / max(1, len(losses))

    model.train()
    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    running_loss = 0.0
    running_micro_batches = 0
    running_grad_norm = 0.0
    running_optimizer_steps = 0
    while step < total_steps:
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=use_amp,
            ):
                _, loss = model(x, y)
                loss = loss / accum

            if use_fp16:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(loss.item())
            running_micro_batches += 1
            micro_step += 1

            if micro_step % accum == 0:
                if use_fp16:
                    scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                running_grad_norm += float(grad_norm.item())
                running_optimizer_steps += 1

                # Linear warmup followed by cosine decay.
                warmup = train_cfg["warmup_steps"]
                if step >= schedule_total_steps:
                    lr_mult = 0.0
                elif step < warmup:
                    lr_mult = (step + 1) / max(1, warmup)
                else:
                    progress = min(
                        1.0,
                        (step - warmup) / max(1, schedule_total_steps - warmup),
                    )
                    lr_mult = 0.5 * (1.0 + math.cos(math.pi * progress))
                lr = train_cfg["min_learning_rate"] + (
                    train_cfg["learning_rate"] - train_cfg["min_learning_rate"]
                ) * lr_mult
                for group in optimizer.param_groups:
                    group["lr"] = lr

                optimizer_step_with_cpu_offload(
                    model,
                    optimizer,
                    scaler if use_fp16 else None,
                )
                optimizer.zero_grad(set_to_none=True)

                step += 1
                if step % log_interval == 0 or step == 1:
                    train_loss = mean_metric(running_loss, running_micro_batches, "training loss")
                    mean_grad_norm = mean_metric(
                        running_grad_norm, running_optimizer_steps, "gradient norm"
                    )
                    print(
                        f"step={step} train_loss(avg_window)={train_loss:.4f} "
                        f"grad_norm(avg_window)={mean_grad_norm:.4f} lr={lr:.2e}"
                    )
                    event_logger.log(
                        "train",
                        step=step,
                        metrics={
                            "loss": train_loss,
                            "gradient_norm": mean_grad_norm,
                            "learning_rate": lr,
                        },
                        metadata={
                            "micro_batches": running_micro_batches,
                            "optimizer_steps": running_optimizer_steps,
                            "loss_aggregation": "arithmetic_mean_of_micro_batch_losses",
                        },
                    )
                    running_loss = 0.0
                    running_micro_batches = 0
                    running_grad_norm = 0.0
                    running_optimizer_steps = 0

                if step % train_cfg["eval_interval"] == 0:
                    val_loss = evaluate()
                    perplexity = math.exp(min(val_loss, 20))
                    print(f"step={step} val_loss={val_loss:.4f} perplexity={perplexity:.2f}")
                    event_logger.log(
                        "validation",
                        step=step,
                        metrics={"loss": val_loss, "perplexity": perplexity},
                    )
                    if math.isfinite(val_loss) and (
                        training_state.best_metric is None or val_loss < training_state.best_metric
                    ):
                        training_state.best_metric = val_loss
                        save_training_checkpoint(
                            manager, manager.best_path, step, schedule_total_steps,
                            model, optimizer, scaler, model_cfg, tokenizer_path,
                            tokenizer_sha256, config, training_state,
                        )
                        event_logger.log("best_checkpoint_saved", step=step, metrics={"validation_loss": val_loss})

                if step % train_cfg["save_interval"] == 0 or step == total_steps:
                    training_state.global_step = step
                    path = checkpoint_dir / "biotextgpt.pt"
                    save_training_checkpoint(
                        manager, path, step, schedule_total_steps, model, optimizer,
                        scaler, model_cfg, tokenizer_path, tokenizer_sha256, config,
                        training_state,
                    )
                    save_training_checkpoint(
                        manager, manager.latest_path, step, schedule_total_steps,
                        model, optimizer, scaler, model_cfg, tokenizer_path,
                        tokenizer_sha256, config, training_state,
                    )
                    event_logger.log("checkpoint_saved", step=step, metadata={"path": str(path)})
                    print("Saved checkpoint:", path)

                if step >= total_steps:
                    break
        else:
            continue
        break

    # Always save a final checkpoint.
    training_state.global_step = step
    path = checkpoint_dir / "biotextgpt.pt"
    save_training_checkpoint(
        manager, path, step, schedule_total_steps, model, optimizer, scaler,
        model_cfg, tokenizer_path, tokenizer_sha256, config, training_state,
    )
    save_training_checkpoint(
        manager, manager.latest_path, step, schedule_total_steps, model,
        optimizer, scaler, model_cfg, tokenizer_path, tokenizer_sha256, config,
        training_state,
    )
    event_logger.log("training_finished", step=step)
    print("Training finished. Final checkpoint:", path)


if __name__ == "__main__":
    main()
