from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset


class AminoAcidTokenizer:
    """Character-level tokenizer for canonical and ambiguous amino acids."""

    PAD_ID = 0
    UNK_ID = 1
    MASK_ID = 2
    CLS_ID = 3
    SEP_ID = 4
    RESIDUES = "ACDEFGHIKLMNPQRSTVWYBZJXUO"
    TOKEN_OFFSET = 5

    def __init__(self) -> None:
        self.token_to_id = {
            residue: index + self.TOKEN_OFFSET
            for index, residue in enumerate(self.RESIDUES)
        }
        self.id_to_token = {
            token_id: residue
            for residue, token_id in self.token_to_id.items()
        }
        self.vocab_size = self.TOKEN_OFFSET + len(self.RESIDUES)

    def encode(self, sequence: str) -> list[int]:
        return [
            self.token_to_id.get(residue, self.UNK_ID)
            for residue in sequence.upper()
            if not residue.isspace()
        ]

    def decode(self, token_ids: list[int]) -> str:
        decoded: list[str] = []
        for token_id in token_ids:
            if token_id in self.id_to_token:
                decoded.append(self.id_to_token[token_id])
            elif token_id == self.UNK_ID:
                decoded.append("X")
        return "".join(decoded)


class ProteinMaskedDataset(Dataset):
    """JSONL-backed protein sequence dataset for masked language modeling."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: AminoAcidTokenizer | None = None,
        max_length: int = 1024,
        mask_probability: float = 0.15,
        min_window_tokens: int = 1,
        seed: int = 42,
    ):
        self.jsonl_path = Path(jsonl_path)
        if not self.jsonl_path.exists():
            raise FileNotFoundError(self.jsonl_path)
        if max_length <= 0:
            raise ValueError("max_length must be positive.")
        if not 0.0 < mask_probability < 1.0:
            raise ValueError("mask_probability must be between 0 and 1.")
        if min_window_tokens <= 0:
            raise ValueError("min_window_tokens must be positive.")

        self.tokenizer = tokenizer or AminoAcidTokenizer()
        self.max_length = max_length
        self.mask_probability = mask_probability
        self.min_window_tokens = min_window_tokens
        self.seed = seed
        self.epoch = 0
        self.samples: list[tuple[int, int, int]] = []
        self._file = None
        self._file_pid: int | None = None
        self._build_index()

    def _build_index(self) -> None:
        with self.jsonl_path.open("rb") as file:
            while True:
                offset = file.tell()
                line = file.readline()
                if not line:
                    break
                if not line.strip():
                    continue
                record = json.loads(line)
                sequence = record.get("sequence")
                if not isinstance(sequence, str):
                    raise ValueError(
                        f"Record at byte offset {offset} must have a string sequence."
                    )
                sequence_length = len(sequence.strip())
                for start in range(0, sequence_length, self.max_length):
                    count = min(self.max_length, sequence_length - start)
                    if count >= self.min_window_tokens:
                        self.samples.append((offset, start, count))

        if not self.samples:
            raise ValueError(f"No valid protein sequences found in {self.jsonl_path}.")
        print(f"[Protein Dataset] {self.jsonl_path.name}: {len(self.samples):,} windows")

    def __len__(self) -> int:
        return len(self.samples)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _get_file(self):
        pid = os.getpid()
        if self._file is None or self._file_pid != pid:
            if self._file is not None:
                self._file.close()
            self._file = self.jsonl_path.open("rb", buffering=1024 * 1024)
            self._file_pid = pid
        return self._file

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None
            self._file_pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_file"] = None
        state["_file_pid"] = None
        return state

    def _make_rng(self, index: int) -> random.Random:
        return random.Random(self.seed + self.epoch * 1_000_003 + index * 9_176)

    def _apply_mlm(
        self,
        token_ids: list[int],
        rng: random.Random,
    ) -> tuple[list[int], list[int]]:
        input_ids = token_ids.copy()
        labels = [-100] * len(token_ids)
        eligible = [
            index
            for index, token_id in enumerate(token_ids)
            if token_id >= self.tokenizer.TOKEN_OFFSET
        ]
        if not eligible:
            raise ValueError("Protein sequence has no valid amino-acid tokens.")

        target_count = max(1, round(len(eligible) * self.mask_probability))
        targets = set(rng.sample(eligible, min(target_count, len(eligible))))
        for position in targets:
            labels[position] = token_ids[position]
            choice = rng.random()
            if choice < 0.80:
                input_ids[position] = self.tokenizer.MASK_ID
            elif choice < 0.90:
                input_ids[position] = rng.randrange(
                    self.tokenizer.TOKEN_OFFSET,
                    self.tokenizer.vocab_size,
                )
        return input_ids, labels

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        offset, start, count = self.samples[index]
        file = self._get_file()
        file.seek(offset)
        record = json.loads(file.readline())
        sequence = record["sequence"].strip()[start:start + count]
        token_ids = self.tokenizer.encode(sequence)
        input_ids, labels = self._apply_mlm(token_ids, self._make_rng(index))

        attention_mask = [1] * len(input_ids)
        padding = self.max_length - len(input_ids)
        if padding < 0:
            raise RuntimeError("Protein window exceeds max_length.")
        input_ids.extend([self.tokenizer.PAD_ID] * padding)
        labels.extend([-100] * padding)
        attention_mask.extend([0] * padding)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def protein_mlm_collate(
    batch: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    return {
        key: torch.stack([item[key] for item in batch])
        for key in ("input_ids", "labels", "attention_mask")
    }


def create_protein_dataloader(
    dataset: ProteinMaskedDataset,
    batch_size: int = 1,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
    seed: int = 42,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=protein_mlm_collate,
        generator=generator,
        persistent_workers=False,
    )
