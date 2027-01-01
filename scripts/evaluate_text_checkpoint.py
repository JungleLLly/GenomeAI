"""Evaluate a trained BioTextGPT checkpoint over the complete held-out test corpus.

Evaluation uses non-overlapping context windows of at most max_seq_len tokens.
Every next-token target in the tokenized test stream is scored exactly once.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

import torch
import torch.nn.functional as F
import yaml
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from check_text_checkpoint import load_text_checkpoint
from train_biotextgpt import tokenize_corpus


def iter_non_overlapping_blocks(
    token_ids: torch.Tensor,
    block_size: int,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Yield contiguous x/y blocks; score every next-token target once."""
    if token_ids.ndim != 1 or token_ids.dtype != torch.long:
        raise ValueError("token_ids must be a one-dimensional torch.long tensor")
    if block_size < 1:
        raise ValueError("block_size must be positive")

    for start in range(0, max(0, token_ids.numel() - 1), block_size):
        end = min(start + block_size, token_ids.numel() - 1)
        x = token_ids[start:end]
        y = token_ids[start + 1 : end + 1]
        if x.numel():
            yield x, y


def evaluate_tokens(
    model: torch.nn.Module,
    token_ids: torch.Tensor,
    *,
    block_size: int,
    device: torch.device,
    use_bf16: bool,
) -> dict:
    model.eval()
    total_loss = 0.0
    total_targets = 0
    blocks = 0

    with torch.inference_mode():
        for x, y in iter_non_overlapping_blocks(token_ids, block_size):
            x = x.unsqueeze(0).to(device)
            y = y.unsqueeze(0).to(device)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                logits, _ = model(x)
            loss_sum = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                y.reshape(-1),
                reduction="sum",
            )
            count = y.numel()
            total_loss += float(loss_sum.item())
            total_targets += count
            blocks += 1

    if total_targets == 0:
        raise ValueError("Test corpus does not contain any next-token targets.")

    mean_loss = total_loss / total_targets
    return {
        "mean_cross_entropy_loss": mean_loss,
        "perplexity": math.exp(min(mean_loss, 20.0)),
        "target_tokens": total_targets,
        "evaluation_blocks": blocks,
        "block_size": block_size,
        "window_policy": "non_overlapping; each next-token target scored exactly once",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "best.pt")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "biotextgpt.yaml")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer" / "tokenizer.json")
    parser.add_argument("--test-corpus", type=Path, default=ROOT / "data" / "processed" / "text_training" / "test.txt")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "text_test_evaluation.json")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available.")
    if not args.test_corpus.is_file():
        raise FileNotFoundError(f"Test corpus not found: {args.test_corpus}")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    token_ids = tokenize_corpus(tokenizer, args.test_corpus)
    if token_ids.numel() < 2:
        raise ValueError("Test corpus must tokenize to at least two tokens.")

    model, state, metadata, _ = load_text_checkpoint(
        args.checkpoint, args.config, args.tokenizer, device
    )
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    block_size = int(metadata["model_config"]["max_seq_len"])
    metrics = evaluate_tokens(
        model,
        token_ids,
        block_size=block_size,
        device=device,
        use_bf16=use_bf16,
    )

    result = {
        "evaluation": "text_test_set",
        "checkpoint": str(args.checkpoint),
        "checkpoint_global_step": state.global_step,
        "checkpoint_best_metric": state.best_metric,
        "modality": state.modality,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "precision": "bfloat16 autocast" if use_bf16 else "float32",
        "test_corpus": str(args.test_corpus),
        "tokenizer_sha256": __import__("hashlib").sha256(args.tokenizer.read_bytes()).hexdigest(),
        "tokenized_test_tokens": int(token_ids.numel()),
        "scored_next_token_targets": metrics["target_tokens"],
        "evaluation_blocks": metrics["evaluation_blocks"],
        "block_size": metrics["block_size"],
        "window_policy": metrics["window_policy"],
        "mean_cross_entropy_loss": metrics["mean_cross_entropy_loss"],
        "perplexity": metrics["perplexity"],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Test set evaluation: PASS")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print("Report:", args.output)


if __name__ == "__main__":
    main()
