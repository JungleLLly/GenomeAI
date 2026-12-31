from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from genome_models.dna.dataset import DNAMaskedDataset, dna_mlm_collate


class RNAKmerTokenizer:
    """RNA k-mer tokenizer. T is accepted and normalized to U."""

    PAD_ID = 0
    UNK_ID = 1
    MASK_ID = 2
    CLS_ID = 3
    SEP_ID = 4
    BASE_TO_INT = {"A": 0, "C": 1, "G": 2, "U": 3}
    INT_TO_BASE = "ACGU"

    def __init__(self, k: int = 6, stride: int = 1):
        if k <= 0:
            raise ValueError("k must be positive")
        if stride <= 0:
            raise ValueError("stride must be positive")
        self.k = k
        self.stride = stride
        self.num_kmers = 4 ** k
        self.vocab_size = self.num_kmers + 5
        self.kmer_offset = 5

    def encode(self, sequence: str) -> list[int]:
        sequence = sequence.upper().replace("T", "U")
        if len(sequence) < self.k:
            return []

        tokens: list[int] = []
        for start in range(0, len(sequence) - self.k + 1, self.stride):
            kmer = sequence[start:start + self.k]
            value = 0
            valid = True
            for base in kmer:
                base_id = self.BASE_TO_INT.get(base)
                if base_id is None:
                    valid = False
                    break
                value = value * 4 + base_id
            tokens.append(value + self.kmer_offset if valid else self.UNK_ID)
        return tokens

    def decode_kmer(self, token_id: int) -> str:
        value = int(token_id) - self.kmer_offset
        if not 0 <= value < self.num_kmers:
            raise ValueError(f"Invalid k-mer token ID: {token_id}")
        chars = ["A"] * self.k
        for index in range(self.k - 1, -1, -1):
            chars[index] = self.INT_TO_BASE[value % 4]
            value //= 4
        return "".join(chars)

    def decode(self, token_ids: list[int]) -> str:
        result = ""
        for token_id in token_ids:
            if token_id < self.kmer_offset:
                continue
            kmer = self.decode_kmer(token_id)
            if not result:
                result = kmer
                continue
            overlap = self.k - self.stride
            if overlap <= 0:
                result += kmer
            elif result[-overlap:] == kmer[:overlap]:
                result += kmer[overlap:]
            else:
                raise ValueError(
                    f"Inconsistent overlapping k-mers: "
                    f"{result[-overlap:]} != {kmer[:overlap]}"
                )
        return result


class RNAMaskedDataset(DNAMaskedDataset):
    """JSONL-backed RNA/transcript dataset for masked language modeling."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: RNAKmerTokenizer | None = None,
        max_length: int = 1024,
        mask_probability: float = 0.15,
        mean_span_length: float = 3.0,
        overlap_guard: bool = True,
        min_window_tokens: int = 32,
        seed: int = 42,
    ):
        super().__init__(
            jsonl_path=jsonl_path,
            tokenizer=tokenizer or RNAKmerTokenizer(k=6, stride=1),
            max_length=max_length,
            mask_probability=mask_probability,
            mean_span_length=mean_span_length,
            overlap_guard=overlap_guard,
            min_window_tokens=min_window_tokens,
            seed=seed,
        )


def rna_mlm_collate(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    return dna_mlm_collate(batch)


def create_rna_dataloader(
    dataset: RNAMaskedDataset,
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
        collate_fn=rna_mlm_collate,
        generator=generator,
        persistent_workers=False,
    )
