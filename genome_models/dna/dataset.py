from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset, DataLoader


class DNAKmerTokenizer:
    """
    DNA k-mer tokenizer.

    Special tokens:
        PAD = 0
        UNK = 1
        MASK = 2
        CLS = 3
        SEP = 4

    Valid k-mer IDs: 5 ... 5 + 4**k - 1
    """

    PAD_ID = 0
    UNK_ID = 1
    MASK_ID = 2
    CLS_ID = 3
    SEP_ID = 4

    BASE_TO_INT = {
        "A": 0,
        "C": 1,
        "G": 2,
        "T": 3,
    }

    INT_TO_BASE = "ACGT"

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
        """Convert a DNA sequence into k-mer token IDs."""

        sequence = sequence.upper().replace("U", "T")

        if len(sequence) < self.k:
            return []

        tokens = []

        for start in range(
            0,
            len(sequence) - self.k + 1,
            self.stride,
        ):
            kmer = sequence[start:start + self.k]

            value = 0
            valid = True

            for base in kmer:
                base_id = self.BASE_TO_INT.get(base)

                if base_id is None:
                    valid = False
                    break

                value = value * 4 + base_id

            tokens.append(
                value + self.kmer_offset if valid else self.UNK_ID
            )

        return tokens

    def decode_kmer(self, token_id: int) -> str:
        """Decode one ordinary k-mer token."""

        value = int(token_id) - self.kmer_offset

        if not 0 <= value < self.num_kmers:
            raise ValueError(f"Invalid k-mer token ID: {token_id}")

        chars = ["A"] * self.k

        for i in range(self.k - 1, -1, -1):
            chars[i] = self.INT_TO_BASE[value % 4]
            value //= 4

        return "".join(chars)

    def decode(self, token_ids: list[int]) -> str:
        """Decode K-mer tokens into a DNA sequence."""

        result = ""

        for token_id in token_ids:

            # Skip special tokens.
            if token_id < self.kmer_offset:
                continue

            # Decode one K-mer.
            kmer = self.decode_kmer(token_id)

            # First K-mer.
            if not result:
                result = kmer
                continue

            # Number of overlapping bases.
            overlap = self.k - self.stride

            # No overlap: concatenate directly.
            if overlap <= 0:
                result += kmer
                continue

            # Check overlapping bases.
            if result[-overlap:] == kmer[:overlap]:

                # Append only new bases.
                result += kmer[overlap:]

            else:
                raise ValueError(
                    f"Inconsistent overlapping k-mers: "
                    f"{result[-overlap:]} != {kmer[:overlap]}"
                )

        return result


class DNAMaskedDataset(Dataset):
    """
    JSONL-backed DNA dataset for masked language modeling.

    Expected JSONL record:
        {
            "chromosome": "chr22",
            "start": 1000,
            "end": 7144,
            "sequence": "ACGT...",
            "split": "train"
        }

    Each long record is divided into multiple token windows.
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: DNAKmerTokenizer | None = None,
        max_length: int = 1024,
        mask_probability: float = 0.15,
        mean_span_length: float = 3.0,
        overlap_guard: bool = True,
        min_window_tokens: int = 32,
        seed: int = 42,
    ):
        self.jsonl_path = Path(jsonl_path)

        if not self.jsonl_path.exists():
            raise FileNotFoundError(self.jsonl_path)

        if max_length <= 0:
            raise ValueError("max_length must be positive")

        if not 0.0 < mask_probability < 1.0:
            raise ValueError("mask_probability must be between 0 and 1")

        if mean_span_length <= 0:
            raise ValueError("mean_span_length must be positive")

        self.tokenizer = tokenizer or DNAKmerTokenizer(k=6, stride=1)
        self.max_length = max_length
        self.mask_probability = mask_probability
        self.mean_span_length = mean_span_length
        self.overlap_guard = overlap_guard
        self.min_window_tokens = min_window_tokens
        self.seed = seed
        self.epoch = 0

        self.samples: list[tuple[int, int, int]] = []
        self._file = None
        self._file_pid = None

        self._build_index()

    def _build_index(self) -> None:
        """
        Build a lightweight index:
            (byte_offset, token_start, token_count)

        The DNA sequence itself is not retained in RAM.
        """

        with self.jsonl_path.open("rb") as file:
            while True:
                offset = file.tell()
                line = file.readline()

                if not line:
                    break

                if not line.strip():
                    continue

                record = json.loads(line)
                sequence_length = len(record["sequence"])

                total_tokens = max(
                    0,
                    (sequence_length - self.tokenizer.k) // self.tokenizer.stride + 1,
                )

                if total_tokens == 0:
                    continue

                for token_start in range(
                    0,
                    total_tokens,
                    self.max_length,
                ):
                    token_count = min(
                        self.max_length,
                        total_tokens - token_start,
                    )

                    if token_count < self.min_window_tokens:
                        continue

                    self.samples.append(
                        (offset, token_start, token_count)
                    )

        if not self.samples:
            raise ValueError(
                f"No valid DNA windows found in {self.jsonl_path}"
            )

        print(
            f"[DNA Dataset] {self.jsonl_path.name}: "
            f"{len(self.samples):,} windows"
        )

    def __len__(self) -> int:
        return len(self.samples)

    def set_epoch(self, epoch: int) -> None:
        """Change the deterministic masking seed between epochs."""
        self.epoch = int(epoch)

    def _get_file(self):
        """
        Open one file handle per process.

        This avoids sharing file handles between DataLoader workers.
        """

        import os

        pid = os.getpid()

        if self._file is None or self._file_pid != pid:
            if self._file is not None:
                try:
                    self._file.close()
                except Exception:
                    pass

            self._file = self.jsonl_path.open(
                "rb",
                buffering=1024 * 1024,
            )
            self._file_pid = pid

        return self._file

    def close(self) -> None:
        """Close the cached JSONL file handle."""

        if self._file is not None:
            try:
                self._file.close()
            finally:
                self._file = None
                self._file_pid = None

    def __getstate__(self):
        """Remove file handles when a Dataset is pickled on Windows."""

        state = self.__dict__.copy()
        state["_file"] = None
        state["_file_pid"] = None
        return state

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _make_rng(self, index: int) -> random.Random:
        # Stable per sample and epoch, including with DataLoader workers.
        seed = (
            self.seed
            + self.epoch * 1_000_003
            + index * 9_176
        )
        return random.Random(seed)

    
    def _sample_spans(
        self,
        token_count: int,
        rng: random.Random,
        eligible_positions: list[int] | None = None,
    ) -> list[tuple[int, int]]:
        """Sample spans only from eligible token positions."""

        if eligible_positions is None:
            eligible_positions = list(range(token_count))

        eligible = set(eligible_positions)

        if not eligible:
            return []

        target_count = max(
            1,
            round(len(eligible) * self.mask_probability),
        )

        spans = []
        selected = set()
        attempts = 0

        while (
            len(selected) < target_count
            and attempts < len(eligible) * 10
        ):
            attempts += 1

            start = rng.choice(eligible_positions)

            if start in selected:
                continue

            probability = 1.0 / self.mean_span_length
            length = 1

            while rng.random() > probability and length < token_count:
                length += 1

            for position in range(start, min(token_count, start + length)):
                if position not in eligible:
                    break
                selected.add(position)

        if not selected:
            selected.add(rng.choice(eligible_positions))

        sorted_positions = sorted(selected)

        span_start = sorted_positions[0]
        previous = sorted_positions[0]

        for position in sorted_positions[1:]:
            if position != previous + 1:
                spans.append((span_start, previous + 1))
                span_start = position

            previous = position

        spans.append((span_start, previous + 1))

        return spans


    def _apply_mlm(
        self,
        token_ids: list[int],
        rng: random.Random,
    ) -> tuple[list[int], list[int]]:
        """
        Apply span masking and overlap guard.

        Original target positions contribute to MLM loss.
        Guard positions are masked but have label -100.
        """

        token_count = len(token_ids)

        input_ids = token_ids.copy()
        labels = [-100] * token_count

        eligible_positions = [
            i
            for i, token_id in enumerate(token_ids)
            if token_id >= self.tokenizer.kmer_offset
        ]

        if not eligible_positions:
            raise RuntimeError(
                "No valid A/C/G/T k-mers available for MLM."
            )

        spans = self._sample_spans(
            token_count,
            rng,
            eligible_positions=eligible_positions,
        )

        target_positions = set()

        for start, end in spans:
            target_positions.update(range(start, end))

        # Find all nucleotide positions covered by target k-mers.
        stride = self.tokenizer.stride
        k = self.tokenizer.k

        # Total nucleotide length represented by this token window.
        base_count = (
            (token_count - 1) * stride + k
        )

        covered_bases = [False] * base_count

        # Mark every nucleotide covered by target k-mers.
        for position in target_positions:

            base_start = position * stride
            base_end = base_start + k

            for base_position in range(base_start, base_end):
                covered_bases[base_position] = True

        # Target tokens must always be masked/replaced.
        guard_positions = set(target_positions)

        if self.overlap_guard:

            for position in range(token_count):

                base_start = position * stride
                base_end = base_start + k

                overlaps = any(
                    covered_bases[base_start:base_end]
                )

                if overlaps:
                    guard_positions.add(position)

        # Only original targets are prediction labels.
        for position in target_positions:
            labels[position] = token_ids[position]

        # Mask every guard token to prevent direct overlap leakage.
        for position in guard_positions:
            if position not in target_positions:
                input_ids[position] = self.tokenizer.MASK_ID
                continue

            choice = rng.random()

            if choice < 0.80:
                input_ids[position] = self.tokenizer.MASK_ID

            elif choice < 0.90:
                input_ids[position] = rng.randrange(
                    self.tokenizer.kmer_offset,
                    self.tokenizer.vocab_size,
                )

            # Remaining 10% stays unchanged.

        return input_ids, labels

    def __getitem__(self, index: int) -> dict[str, Any]:
        offset, token_start, token_count = self.samples[index]

        file = self._get_file()
        file.seek(offset)

        record = json.loads(file.readline())

        # With stride=1, token i starts at nucleotide i.
        base_start = token_start * self.tokenizer.stride
        base_length = (
            (token_count - 1) * self.tokenizer.stride
            + self.tokenizer.k
        )

        sequence = record["sequence"][
            base_start:base_start + base_length
        ]

        token_ids = self.tokenizer.encode(sequence)

        token_ids = token_ids[:token_count]

        if not token_ids:
            raise RuntimeError(
                f"Empty token sequence at dataset index {index}"
            )

        rng = self._make_rng(index)

        input_ids, labels = self._apply_mlm(
            token_ids,
            rng,
        )

        attention_mask = [1] * len(input_ids)

        padding_length = self.max_length - len(input_ids)

        if padding_length < 0:
            raise RuntimeError("Token window exceeds max_length")

        input_ids.extend(
            [self.tokenizer.PAD_ID] * padding_length
        )
        labels.extend([-100] * padding_length)
        attention_mask.extend([0] * padding_length)

        return {
            "input_ids": torch.tensor(
                input_ids,
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                labels,
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                attention_mask,
                dtype=torch.long,
            ),
        }


def dna_mlm_collate(batch: list[dict]) -> dict[str, torch.Tensor]:
    """Stack fixed-length DNA MLM samples into a batch."""

    return {
        "input_ids": torch.stack(
            [item["input_ids"] for item in batch]
        ),
        "labels": torch.stack(
            [item["labels"] for item in batch]
        ),
        "attention_mask": torch.stack(
            [item["attention_mask"] for item in batch]
        ),
    }


def create_dna_dataloader(
    dataset: DNAMaskedDataset,
    batch_size: int = 1,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True,
    seed: int = 42,
) -> DataLoader:
    """Create a Windows-compatible DataLoader."""

    generator = torch.Generator()
    generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=dna_mlm_collate,
        generator=generator,
        persistent_workers=False,
    )