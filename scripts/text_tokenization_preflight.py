#!/usr/bin/env python3
"""Count Text corpus tokens and estimate the trainer's retained token memory."""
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
    """Count tokens using the same blank-line boundaries as train_biotextgpt.py."""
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
    if "train" not in corpora or "validation" not in corpora:
        raise ValueError("Both train and validation corpora are required")

    resolved_paths = {name: Path(path).resolve() for name, path in corpora.items()}
    path_owners: dict[Path, str] = {}
    for name, path in resolved_paths.items():
        if path in path_owners:
            raise ValueError(
                f"Corpus path collision: {name} and {path_owners[path]} both use {path}"
            )
        path_owners[path] = name

    splits: dict[str, Any] = {}
    for split, path in corpora.items():
        stats = count_corpus_tokens(tokenizer, path, batch_chars=batch_chars)
        tokens = stats["tokens"]
        stats["blocks"] = max(0, tokens - block_size)
        stats["token_storage_bytes"] = tokens * TORCH_LONG_BYTES
        stats["token_storage_mib"] = round(tokens * TORCH_LONG_BYTES / (1024 ** 2), 3)
        stats["path"] = str(path)
        splits[split] = stats

    train_blocks = splits["train"]["blocks"]
    validation_blocks = splits["validation"]["blocks"]
    trainer_tokens = splits["train"]["tokens"] + splits["validation"]["tokens"]
    trainer_bytes = trainer_tokens * TORCH_LONG_BYTES
    all_split_tokens = sum(item["tokens"] for item in splits.values())
    all_split_bytes = all_split_tokens * TORCH_LONG_BYTES
    test_is_separate = "test" not in splits or (
        resolved_paths["test"] not in {resolved_paths["train"], resolved_paths["validation"]}
    )

    return {
        "tokenizer_vocab_size": tokenizer.get_vocab_size(),
        "block_size": block_size,
        "batch_size": batch_size,
        "window_policy": "sliding stride-1; blocks = max(0, tokens - block_size)",
        "token_storage_dtype": "torch.long",
        "bytes_per_token": TORCH_LONG_BYTES,
        "splits": splits,
        "trainer_retained_token_storage": {
            "included_splits": ["train", "validation"],
            "total_tokens": trainer_tokens,
            "bytes_lower_bound": trainer_bytes,
            "mib_lower_bound": round(trainer_bytes / (1024 ** 2), 3),
            "gib_lower_bound": round(trainer_bytes / (1024 ** 3), 3),
        },
        "all_supplied_splits_token_storage": {
            "total_tokens": all_split_tokens,
            "bytes": all_split_bytes,
            "mib": round(all_split_bytes / (1024 ** 2), 3),
        },
        "checks": {
            "train_has_enough_blocks_for_batch_size": train_blocks >= batch_size,
            "validation_has_at_least_one_block": validation_blocks >= 1,
            "test_path_is_distinct": test_is_separate if "test" in splits else None,
        },
        "ready_for_trainer_data_loading": train_blocks >= batch_size and validation_blocks >= 1,
        "memory_note": (
            "Trainer estimate includes only train and validation token IDs retained as torch.long. "
            "It excludes tokenizer/Python temporaries, model and optimizer memory, DataLoader overhead, "
            "and other processes. Test is counted for reporting only and is not loaded by the trainer."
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
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    corpora = {"train": args.train, "validation": args.validation}
    if args.test is not None:
        corpora["test"] = args.test

    report = build_preflight_report(
        tokenizer,
        corpora,
        block_size=int(config["model"]["max_seq_len"]),
        batch_size=int(config["training"]["batch_size"]),
        batch_chars=args.batch_chars,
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
