from __future__ import annotations

import argparse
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
sys.path.insert(0, str(ROOT / "src"))

from genomegpt.model import BioTextGPT
from genomegpt.data import TokenBlockDataset


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    args = p.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    set_seed(config.get("seed", 42))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    tok = Tokenizer.from_file(args.tokenizer)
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

    total_steps = args.max_steps or train_cfg["max_steps"]
    accum = train_cfg["gradient_accumulation_steps"]
    grad_clip = train_cfg["grad_clip"]
    log_interval = train_cfg["log_interval"]
    checkpoint_dir = Path(config["output"]["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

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
    step = 0
    micro_step = 0
    running_loss = 0.0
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

            running_loss += float(loss.item()) * accum
            micro_step += 1

            if micro_step % accum == 0:
                if use_fp16:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

                # Linear warmup followed by cosine decay.
                warmup = train_cfg["warmup_steps"]
                if step < warmup:
                    lr_mult = (step + 1) / max(1, warmup)
                else:
                    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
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
                    print(f"step={step} train_loss(avg_scaled_window)={running_loss / accum:.4f} lr={lr:.2e}")
                    running_loss = 0.0

                if step % train_cfg["eval_interval"] == 0:
                    val_loss = evaluate()
                    print(f"step={step} val_loss={val_loss:.4f} perplexity={math.exp(min(val_loss, 20)):.2f}")

                if step % train_cfg["save_interval"] == 0 or step == total_steps:
                    payload = {
                        "step": step,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "model_config": model_cfg,
                        "tokenizer_path": str(Path(args.tokenizer).resolve()),
                        "config": config,
                    }
                    path = checkpoint_dir / "biotextgpt.pt"
                    torch.save(payload, path)
                    print("Saved checkpoint:", path)

                if step >= total_steps:
                    break
        else:
            continue
        break

    # Always save a final checkpoint.
    path = checkpoint_dir / "biotextgpt.pt"
    torch.save({
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_config": model_cfg,
        "tokenizer_path": str(Path(args.tokenizer).resolve()),
        "config": config,
    }, path)
    print("Training finished. Final checkpoint:", path)


if __name__ == "__main__":
    main()
