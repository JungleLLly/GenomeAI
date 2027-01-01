"""Load a trained BioTextGPT checkpoint and run a CUDA/CPU forward smoke test."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer

from genome_training.checkpoint import CheckpointManager
from genomegpt.model import BioTextGPT


ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_text_checkpoint(
    checkpoint_path: Path,
    config_path: Path,
    tokenizer_path: Path,
    device: torch.device,
):
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    model_config = dict(config["model"])
    model_config["vocab_size"] = tokenizer.get_vocab_size()

    model = BioTextGPT(
        **model_config,
        gradient_checkpointing=False,
    ).to(device)

    manager = CheckpointManager(checkpoint_path.parent, modality="text")
    state, metadata = manager.load(
        checkpoint_path,
        model=model,
        device=device,
        expected_model_config=model_config,
        restore_rng=False,
        strict_model=True,
    )

    extra = metadata.get("extra", {})
    saved_hash = extra.get("tokenizer_sha256")
    if saved_hash is None:
        raise RuntimeError("Checkpoint is missing tokenizer_sha256 metadata.")
    actual_hash = sha256_file(tokenizer_path)
    if saved_hash != actual_hash:
        raise RuntimeError("Tokenizer SHA-256 does not match the checkpoint.")

    model.eval()
    vocab_size = model_config["vocab_size"]
    input_ids = torch.zeros((1, model_config["max_seq_len"]), dtype=torch.long, device=device)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.inference_mode():
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):
            logits, loss = model(input_ids)

    expected_shape = (1, model_config["max_seq_len"], vocab_size)
    if tuple(logits.shape) != expected_shape:
        raise RuntimeError(
            f"Unexpected logits shape: {tuple(logits.shape)}; expected {expected_shape}."
        )
    if not torch.isfinite(logits).all().item():
        raise RuntimeError("Forward pass produced non-finite logits.")
    if loss is not None:
        raise RuntimeError("Inference forward pass unexpectedly returned a loss.")

    return model, state, metadata, logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "best.pt")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "biotextgpt.yaml")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer" / "tokenizer.json")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available.")

    model, state, metadata, logits = load_text_checkpoint(
        args.checkpoint, args.config, args.tokenizer, device
    )
    print("Checkpoint load test: PASS")
    print("Checkpoint:", args.checkpoint)
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(device))
    print("Modality:", state.modality)
    print("Global step:", state.global_step)
    print("Best metric:", state.best_metric)
    print("Model config:", metadata["model_config"])
    print("Logits shape:", tuple(logits.shape))
    print("Logits dtype:", logits.dtype)
    print("Finite logits:", bool(torch.isfinite(logits).all().item()))


if __name__ == "__main__":
    main()
