#!/usr/bin/env python3
"""Count tokenizer output and estimate Text trainer corpus memory without storing token IDs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml
from tokenizers import Tokenizer

TORCH_LONG_BYTES = 8
DEFAULT_BATCH_CHARS = 1_048_576


def count_corpus_tokens(
    tokenizer: Tokenizer,
    path: Path,
    *,
    batch_chars: int = DEFAULT_BATCH_CHARS,
) -> dict[str, int]:
    """Count tokens using the same blank-line document boundaries as the trainer."""
    if batch_chars < 1:
        raise ValueError("batch_chars must be positive")
    if not path.is_file():
        raise FileNotFoundError(f"Corpus not found: {path}")

    documents: list[str] = []
    document_parts: list[str] = []
    document_chars = 0
    buffered_chars = 0
    token_count = 0
    document_count = 0
    min_document_tokens: int | None = None
    max_document_tokens = 0

    def encode_documents() -> None:
        nonlocal token_count, document_count, min_document_tokens, max_document_tokens
        if not documents:
            return
        for encoding in tokenizer.encode_batch(documents):
            count = len(encoding.ids)
            token_count += count
            document_count += 1
            min_document_tokens = count if min_document_tokens is None else min(min_document_tokens, count)
            max_document_tokens = max(max_document_tokens, count)
        documents.clear()

    with path.open("r", encoding="utf-8") as corpus:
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
    encode_documents()

    return {
        "documents": document_count,
        "tokens": token_count,
        "min_tokens_per_document": min_document_tokens or 0,
        "max_tokens_per_document": max_document_tokens,
    }


def build_preflight_report(
    tokenizer: Tokenizer,
    corpora: dict[str, Path],
    *,
    block_size: int,
    batch_size: int = 1,
    batch_chars: int = DEFAULT_BATCH_CHARS,
) -> dict[str, Any]:
    if block_size < 1:
        raise ValueError("block_size must be positive")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    splits: dict[str, Any] = {}
    total_tokens = 0
    for split, path in corpora.items():
        stats = count_corpus_tokens(tokenizer, path, batch_chars=batch_chars)
        tokens = stats["tokens"]
        # This exactly matches TokenBlockDataset.__len__ (sliding windows, stride 1).
        blocks = max(0, tokens - block_size)
        stats["blocks"] = blocks
        stats["token_storage_bytes"] = tokens * TORCH_LONG_BYTES
        stats["token_storage_mib"] = round(tokens * TORCH_LONG_BYTES / (1024 ** 2), 3)
        stats["path"] = str(path)
        splits[split] = stats
        total_tokens += tokens

    persistent_bytes = total_tokens * TORCH_LONG_BYTES
    train_blocks = splits.get("train", {}).get("blocks", 0)
    validation_blocks = splits.get("validation", {}).get("blocks", 0)
    train_ready = train_blocks >= batch_size
    validation_ready = validation_blocks >= 1

    return {
        "tokenizer_vocab_size": tokenizer.get_vocab_size(),
        "block_size": block_size,
        "batch_size": batch_size,
        "window_policy": "sliding stride-1 windows; blocks = max(0, tokens - block_size)",
        "token_storage_dtype": "torch.long",
        "bytes_per_token": TORCH_LONG_BYTES,
        "total_tokens": total_tokens,
        "persistent_token_storage_bytes_lower_bound": persistent_bytes,
        "persistent_token_storage_mib_lower_bound": round(persistent_bytes / (1024 ** 2), 3),
        "persistent_token_storage_gib_lower_bound": round(persistent_bytes / (1024 ** 3), 3),
        "splits": splits,
        "checks": {
            "train_has_enough_blocks_for_batch_size": train_ready,
            "validation_has_at_least_one_block": validation_ready,
            "test_is_separate": "test" in splits and "test" not in ("train", "validation"),
        },
        "ready_for_trainer_data_loading": train_ready and validation_ready,
        "memory_note": (
            "Lower-bound estimate for retained torch.long token IDs only. It excludes Python/tokenizer "
            "batch temporaries, model/optimizer memory, DataLoader overhead, and other processes. "
            "The current trainer retains train and validation token tensors in memory."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--test", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=Path("configs/biotextgpt.yaml"))
    parser.add_argument("--batch-chars", type=int, default=DEFAULT_BATCH_CHARS)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    block_size = int(config["model"]["max_seq_len"])
    batch_size = int(config["training"]["batch_size"])
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    corpora = {"train": args.train, "validation": args.validation}
    if args.test is not None:
        corpora["test"] = args.test

    report = build_preflight_report(
        tokenizer, corpora, block_size=block_size,
        batch_size=batch_size, batch_chars=args.batch_chars,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"\nReport saved: {args.output.resolve()}")
    return 0 if report["ready_for_trainer_data_loading"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
