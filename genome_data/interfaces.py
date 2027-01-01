from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Protocol, runtime_checkable

import torch
from torch.utils.data import Dataset

from .schema import BioTextRecord, SequenceRecord


@runtime_checkable
class SequenceRecordSource(Protocol):
    """Iterable source of normalized sequence records."""
    def __iter__(self) -> Iterator[SequenceRecord]: ...


@runtime_checkable
class TextRecordSource(Protocol):
    """Iterable source of normalized biomedical text records."""
    def __iter__(self) -> Iterator[BioTextRecord]: ...


@runtime_checkable
class MLMSequenceDataset(Protocol):
    """Common model-facing contract implemented by sequence MLM datasets."""
    modality: str
    def __len__(self) -> int: ...
    def __getitem__(self, index: int) -> Mapping[str, torch.Tensor]: ...


class SequenceDatasetAdapter(Dataset):
    """
    Add a stable modality identity to a legacy MLM Dataset.

    The returned mapping intentionally remains unchanged (input_ids,
    labels, attention_mask), preserving existing model and trainer contracts.
    """
    def __init__(self, dataset: Dataset, modality: str):
        normalized = modality.lower()
        if normalized not in {"dna", "rna", "protein"}:
            raise ValueError(f"Unsupported sequence modality: {modality}")
        self.dataset = dataset
        self.modality = normalized

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Mapping[str, torch.Tensor]:
        item = self.dataset[index]
        required = {"input_ids", "labels", "attention_mask"}
        if not isinstance(item, Mapping) or not required.issubset(item):
            raise TypeError(
                "Legacy MLM Dataset items must contain input_ids, labels, and attention_mask."
            )
        return item

    def set_epoch(self, epoch: int) -> None:
        setter = getattr(self.dataset, "set_epoch", None)
        if callable(setter):
            setter(epoch)
