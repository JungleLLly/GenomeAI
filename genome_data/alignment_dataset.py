from __future__ import annotations

from collections import defaultdict
from functools import partial
import json
import random
from pathlib import Path
from typing import Any, Mapping

import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from .schema import BioTextRecord, Modality, SequenceRecord


_SEQUENCE_ALPHABETS = {
    "dna": frozenset("ACGTN"),
    "rna": frozenset("ACGUN"),
    "protein": frozenset("ACDEFGHIKLMNPQRSTVWYBZJXUO"),
}


def _normalize_mapping(mapping: Mapping[Modality | str, Any], name: str) -> dict[str, Any]:
    if not isinstance(mapping, Mapping) or not mapping:
        raise ValueError(f"{name} must be a non-empty modality mapping.")
    normalized: dict[str, Any] = {}
    for key, value in mapping.items():
        modality = Modality(key).value
        if modality in normalized:
            raise ValueError(f"{name} contains duplicate modality '{modality}'.")
        normalized[modality] = value
    return normalized


def _token_ids(tokenizer: Any, text: str, modality: str) -> list[int]:
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        if not callable(tokenizer):
            raise TypeError(f"Tokenizer for {modality} must be callable or expose encode().")
        encoded = tokenizer(text)
    else:
        encoded = encode(text)
    if hasattr(encoded, "ids"):
        encoded = encoded.ids
    if isinstance(encoded, torch.Tensor):
        encoded = encoded.detach().cpu().tolist()
    if not isinstance(encoded, (list, tuple)):
        raise TypeError(f"Tokenizer for {modality} must return a sequence of token IDs.")
    result: list[int] = []
    for token_id in encoded:
        if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
            raise ValueError(f"Tokenizer for {modality} returned an invalid token ID.")
        result.append(token_id)
    if not result:
        raise ValueError(f"Tokenizer for {modality} returned an empty sequence.")
    return result


class AlignmentDatasetIndex:
    """One-pass index shared by the train and validation datasets.

    Only the requested splits are retained. The test split is deliberately
    excluded by the pretraining orchestrator.
    """

    def __init__(
        self,
        alignment_jsonl: str | Path,
        *,
        record_paths: Mapping[Modality | str, str | Path],
        splits: tuple[str, ...] = ("train", "validation"),
        progress: bool = False,
        progress_interval_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self.alignment_jsonl = Path(alignment_jsonl)
        if not self.alignment_jsonl.is_file():
            raise FileNotFoundError(self.alignment_jsonl)
        if not splits or any(not isinstance(value, str) or not value.strip() for value in splits):
            raise ValueError("splits must contain non-empty split names.")
        if len(set(splits)) != len(splits):
            raise ValueError("splits must not contain duplicates.")
        if progress_interval_bytes <= 0:
            raise ValueError("progress_interval_bytes must be positive.")
        self.splits = tuple(splits)
        self.record_paths = {
            key: Path(value)
            for key, value in _normalize_mapping(record_paths, "record_paths").items()
        }
        self.samples_by_split: dict[str, list[dict[str, Any]]] = {
            split: [] for split in self.splits
        }
        required_record_ids: dict[str, set[str]] = defaultdict(set)
        required_record_splits: dict[str, dict[str, set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )
        seen_by_split: dict[str, set[str]] = {split: set() for split in self.splits}
        self.scan_counts = {"alignment": 0, **{key: 0 for key in self.record_paths}}

        def report(path: Path, label: str, bytes_read: int, total: int, next_report: int) -> int:
            if progress and (bytes_read >= next_report or bytes_read >= total):
                percent = 100.0 if total == 0 else min(100.0, bytes_read * 100.0 / total)
                print(
                    f"[alignment-index] {label}: {bytes_read:,}/{total:,} bytes "
                    f"({percent:.1f}%)",
                    flush=True,
                )
                while next_report <= bytes_read:
                    next_report += progress_interval_bytes
            return next_report

        alignment_size = self.alignment_jsonl.stat().st_size
        if progress:
            print(
                f"[alignment-index] scanning alignment metadata: {self.alignment_jsonl} "
                f"({alignment_size:,} bytes)",
                flush=True,
            )
        with self.alignment_jsonl.open("rb") as handle:
            next_report = progress_interval_bytes
            line_number = 0
            while True:
                line = handle.readline()
                if not line:
                    break
                line_number += 1
                next_report = report(
                    self.alignment_jsonl, "alignment", handle.tell(),
                    alignment_size, next_report,
                )
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    raise ValueError(
                        f"Invalid alignment JSONL at line {line_number}."
                    ) from exc
                split = item.get("split")
                if split not in self.samples_by_split:
                    continue
                example_id = item.get("example_id")
                pair = item.get("pair")
                if not isinstance(example_id, str) or not example_id:
                    raise ValueError(f"Alignment line {line_number} has no example_id.")
                if example_id in seen_by_split[split]:
                    raise ValueError(f"Duplicate alignment example_id: {example_id}")
                if not isinstance(pair, dict):
                    raise ValueError(f"Alignment example '{example_id}' has no pair object.")
                source_modality = Modality(pair.get("source_modality")).value
                target_modality = Modality(pair.get("target_modality")).value
                source_id = pair.get("source_record_id")
                target_id = pair.get("target_record_id")
                if not isinstance(source_id, str) or not source_id:
                    raise ValueError(f"Alignment example '{example_id}' has invalid source_record_id.")
                if not isinstance(target_id, str) or not target_id:
                    raise ValueError(f"Alignment example '{example_id}' has invalid target_record_id.")
                for modality, record_id in (
                    (source_modality, source_id), (target_modality, target_id)
                ):
                    if modality not in self.record_paths:
                        raise ValueError(f"No record path configured for modality '{modality}'.")
                    required_record_ids[modality].add(record_id)
                    required_record_splits[modality][record_id].add(split)
                seen_by_split[split].add(example_id)
                self.samples_by_split[split].append({
                    "example_id": example_id,
                    "pair": pair,
                    "source_modality": source_modality,
                    "target_modality": target_modality,
                })
        self.scan_counts["alignment"] = 1
        for split, samples in self.samples_by_split.items():
            if not samples:
                raise ValueError(f"No alignment examples found for split '{split}'.")

        self.record_offsets: dict[str, dict[str, int]] = {}
        for modality, path in self.record_paths.items():
            wanted = required_record_ids.get(modality, set())
            if not path.is_file():
                if wanted:
                    raise FileNotFoundError(path)
                self.record_offsets[modality] = {}
                continue
            conflicting = {
                record_id: splits_for_id
                for record_id, splits_for_id in required_record_splits.get(modality, {}).items()
                if len(splits_for_id) > 1
            }
            if conflicting:
                record_id = next(iter(conflicting))
                raise ValueError(
                    f"Record '{record_id}' is referenced across splits "
                    f"{sorted(conflicting[record_id])}."
                )
            offsets: dict[str, int] = {}
            total = path.stat().st_size
            if progress:
                print(
                    f"[alignment-index] scanning {modality}: {path} ({total:,} bytes)",
                    flush=True,
                )
            with path.open("rb") as handle:
                next_report = progress_interval_bytes
                while True:
                    offset = handle.tell()
                    line = handle.readline()
                    if not line:
                        break
                    next_report = report(
                        path, modality, handle.tell(), total, next_report,
                    )
                    if not line.strip():
                        continue
                    try:
                        record = json.loads(line)
                    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                        raise ValueError(
                            f"Invalid {modality} JSONL record near byte offset {offset} in {path}."
                        ) from exc
                    record_id = record.get("record_id")
                    if record_id not in wanted:
                        continue
                    if record_id in offsets:
                        raise ValueError(f"Duplicate record_id '{record_id}' in {path}.")
                    expected_split = next(iter(required_record_splits[modality][record_id]))
                    record_split = record.get("split")
                    if record_split is not None and record_split != expected_split:
                        raise ValueError(
                            f"Record '{record_id}' belongs to split '{record_split}', "
                            f"but alignment dataset split is '{expected_split}'."
                        )
                    if modality != Modality.TEXT.value:
                        actual_modality = Modality(record.get("modality")).value
                        if actual_modality != modality:
                            raise ValueError(
                                f"Record '{record_id}' is {actual_modality}, expected {modality}."
                            )
                    offsets[record_id] = offset
            missing = wanted - offsets.keys()
            if missing:
                preview = ", ".join(sorted(missing)[:5])
                raise ValueError(
                    f"{len(missing)} {modality} record(s) referenced by alignment "
                    f"examples are missing from {path}: {preview}"
                )
            self.record_offsets[modality] = offsets
            self.scan_counts[modality] = 1
        if progress:
            print(
                "[alignment-index] complete: "
                + ", ".join(f"{name} scans={count}" for name, count in self.scan_counts.items()),
                flush=True,
            )


class AlignmentPairDataset(Dataset):
    """Lazy JSONL-backed dataset that tokenizes evidence-backed alignment pairs.

    A prebuilt AlignmentDatasetIndex may be shared by train and validation
    datasets so large source files are scanned only once per training run.
    Record payloads remain lazily read from their original JSONL files.
    """

    def __init__(
        self,
        alignment_jsonl: str | Path,
        *,
        record_paths: Mapping[Modality | str, str | Path],
        tokenizers: Mapping[Modality | str, Any],
        split: str = "train",
        max_lengths: int | Mapping[Modality | str, int] = 1024,
        index: AlignmentDatasetIndex | None = None,
    ) -> None:
        self._handles: dict[str, Any] = {}
        self.alignment_jsonl = Path(alignment_jsonl)
        if not isinstance(split, str) or not split.strip():
            raise ValueError("split must be a non-empty string.")
        self.split = split
        self.record_paths = {
            key: Path(value)
            for key, value in _normalize_mapping(record_paths, "record_paths").items()
        }
        self.tokenizers = _normalize_mapping(tokenizers, "tokenizers")
        if isinstance(max_lengths, int):
            if max_lengths <= 0:
                raise ValueError("max_lengths must be positive.")
            self.max_lengths = {key: max_lengths for key in self.record_paths}
        else:
            self.max_lengths = _normalize_mapping(max_lengths, "max_lengths")
            for key, value in self.max_lengths.items():
                if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                    raise ValueError(f"max_lengths[{key!r}] must be a positive integer.")

        self.pad_token_ids: dict[str, int] = {}
        for modality, tokenizer in self.tokenizers.items():
            pad_id = getattr(tokenizer, "PAD_ID", getattr(tokenizer, "pad_token_id", 0))
            if isinstance(pad_id, bool) or not isinstance(pad_id, int) or pad_id < 0:
                raise ValueError(f"Tokenizer for {modality} has an invalid padding token ID.")
            self.pad_token_ids[modality] = pad_id

        self.index = index or AlignmentDatasetIndex(
            self.alignment_jsonl,
            record_paths=self.record_paths,
            splits=(self.split,),
        )
        if self.index.alignment_jsonl.resolve() != self.alignment_jsonl.resolve():
            raise ValueError("Shared alignment index points to a different alignment JSONL.")
        if self.index.record_paths != self.record_paths:
            raise ValueError("Shared alignment index record paths do not match this dataset.")
        self.samples = list(self.index.samples_by_split.get(self.split, ()))
        if not self.samples:
            raise ValueError(f"No alignment examples found for split '{self.split}'.")
        for sample in self.samples:
            for modality in (sample["source_modality"], sample["target_modality"]):
                if modality not in self.tokenizers:
                    raise ValueError(f"No tokenizer configured for modality '{modality}'.")
                if modality not in self.max_lengths:
                    raise ValueError(f"No max length configured for modality '{modality}'.")
        self._record_offsets = self.index.record_offsets

    def __len__(self) -> int:
        return len(self.samples)

    def _read_record(self, modality: str, record_id: str) -> dict[str, Any]:
        path = self.record_paths[modality]
        handle = self._handles.get(modality)
        if handle is None or handle.closed:
            handle = path.open("rb", buffering=1024 * 1024)
            self._handles[modality] = handle
        handle.seek(self._record_offsets[modality][record_id])
        return json.loads(handle.readline())

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_handles"] = {}
        return state

    def close(self) -> None:
        handles = getattr(self, "_handles", None)
        if handles is None:
            return
        for handle in handles.values():
            handle.close()
        handles.clear()

    def __del__(self):
        self.close()

    def _encode_record(self, modality: str, record_id: str) -> torch.Tensor:
        payload = self._read_record(modality, record_id)
        if modality == Modality.TEXT.value:
            record = BioTextRecord.from_dict(payload)
            content = record.text
        else:
            record = SequenceRecord.from_dict(payload)
            if record.modality.value != modality:
                raise ValueError(
                    f"Record '{record_id}' modality does not match alignment metadata."
                )
            content = record.sequence
            allowed = _SEQUENCE_ALPHABETS[modality]
            invalid_symbols = sorted(set(content.upper()) - allowed)
            if invalid_symbols:
                preview = "".join(invalid_symbols)
                raise ValueError(
                    f"Record '{record_id}' contains invalid {modality} symbols: {preview!r}. "
                    f"Allowed alphabet: {''.join(sorted(allowed))}."
                )
        ids = _token_ids(self.tokenizers[modality], content, modality)
        ids = ids[: self.max_lengths[modality]]
        if not ids:
            raise ValueError(
                f"Record '{record_id}' became empty after truncation for {modality}."
            )
        return torch.tensor(ids, dtype=torch.long)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        pair = sample["pair"]
        source_modality = sample["source_modality"]
        target_modality = sample["target_modality"]
        return {
            "example_id": sample["example_id"],
            "source_modality": source_modality,
            "target_modality": target_modality,
            "source_record_id": pair["source_record_id"],
            "target_record_id": pair["target_record_id"],
            "source_input_ids": self._encode_record(
                source_modality, pair["source_record_id"]
            ),
            "target_input_ids": self._encode_record(
                target_modality, pair["target_record_id"]
            ),
            "relation_id": pair.get("relation_id"),
            "relation_type": pair.get("relation_type"),
            "evidence": pair.get("evidence", []),
            "qualifiers": pair.get("qualifiers", {}),
            "split": self.split,
        }


def alignment_pair_collate(
    batch: list[dict[str, Any]],
    *,
    pad_token_ids: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Pad and group examples by directed modality pair.

    A batch may contain different modality combinations. Each group is returned
    separately so tensors from different tokenizers/vocabularies are never
    mixed into one model input.
    """
    if not batch:
        raise ValueError("Cannot collate an empty alignment batch.")
    padding_ids = dict(pad_token_ids or {})
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in batch:
        key = f"{item['source_modality']}_to_{item['target_modality']}"
        grouped[key].append(item)

    groups: dict[str, dict[str, Any]] = {}
    for key in sorted(grouped):
        items = grouped[key]
        source_modality = items[0]["source_modality"]
        target_modality = items[0]["target_modality"]

        def padded(items_for_side: list[dict[str, Any]], field: str, pad_id: int):
            sequences = [item[field] for item in items_for_side]
            width = max(sequence.numel() for sequence in sequences)
            ids = torch.full((len(sequences), width), pad_id, dtype=torch.long)
            mask = torch.zeros((len(sequences), width), dtype=torch.bool)
            for row, sequence in enumerate(sequences):
                ids[row, : sequence.numel()] = sequence
                mask[row, : sequence.numel()] = True
            return ids, mask

        source_ids, source_mask = padded(
            items, "source_input_ids", padding_ids.get(source_modality, 0)
        )
        target_ids, target_mask = padded(
            items, "target_input_ids", padding_ids.get(target_modality, 0)
        )
        groups[key] = {
            "source_modality": source_modality,
            "target_modality": target_modality,
            "source_input_ids": source_ids,
            "source_attention_mask": source_mask,
            "target_input_ids": target_ids,
            "target_attention_mask": target_mask,
            "metadata": [
                {
                    name: item[name]
                    for name in (
                        "example_id", "source_record_id", "target_record_id",
                        "relation_id", "relation_type", "evidence", "qualifiers", "split",
                    )
                }
                for item in items
            ],
        }
    return {"groups": groups, "group_keys": tuple(sorted(groups))}



class ModalityPairBatchSampler(Sampler):
    """Batch only one directed modality pair at a time for contrastive training."""

    def __init__(self, dataset, *, batch_size, shuffle=True, seed=42,
                 singleton_policy="error"):
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 2:
            raise ValueError("batch_size must be an integer of at least 2.")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("seed must be an integer.")
        if singleton_policy not in ("error", "drop"):
            raise ValueError("singleton_policy must be 'error' or 'drop'.")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        grouped = defaultdict(list)
        for index, sample in enumerate(dataset.samples):
            key = sample["source_modality"] + "_to_" + sample["target_modality"]
            grouped[key].append(index)
        self.singleton_groups = {
            key: tuple(values) for key, values in grouped.items() if len(values) == 1
        }
        if self.singleton_groups and singleton_policy == "error":
            names = ", ".join(sorted(self.singleton_groups))
            raise ValueError(
                "Singleton modality groups cannot train InfoNCE: " + names
                + ". Set singleton_policy='drop' to exclude them explicitly."
            )
        self.groups = {
            key: values for key, values in grouped.items() if len(values) >= 2
        }
        if not self.groups:
            raise ValueError("No modality-pair group has at least two examples.")

    def set_epoch(self, epoch):
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("epoch must be a non-negative integer.")
        self.epoch = epoch

    def _make_batches(self, indices):
        values = list(indices)
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(values)
        chunks = [
            values[start:start + self.batch_size]
            for start in range(0, len(values), self.batch_size)
        ]
        if len(chunks) > 1 and len(chunks[-1]) == 1:
            chunks[-2].extend(chunks.pop())
        return chunks

    def __iter__(self):
        batches = []
        for key in sorted(self.groups):
            batches.extend(self._make_batches(self.groups[key]))
        if self.shuffle:
            random.Random(self.seed + self.epoch + 1000003).shuffle(batches)
        yield from batches

    def __len__(self):
        count = 0
        for values in self.groups.values():
            n_batches = (len(values) + self.batch_size - 1) // self.batch_size
            if n_batches > 1 and len(values) % self.batch_size == 1:
                n_batches -= 1
            count += n_batches
        return count



def create_alignment_dataloader(
    dataset: AlignmentPairDataset,
    *,
    batch_size: int = 8,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 42,
    group_by_modality_pair: bool = False,
    singleton_policy: str = "error",
) -> DataLoader:
    """Create a Windows-friendly alignment DataLoader.

    Pair-aware mode makes each batch homogeneous by directed modality pair.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")
    if group_by_modality_pair and batch_size < 2:
        raise ValueError("pair-aware contrastive batch_size must be at least 2.")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer.")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")
    generator = torch.Generator()
    generator.manual_seed(seed)
    collate = partial(alignment_pair_collate, pad_token_ids=dataset.pad_token_ids)
    if group_by_modality_pair:
        sampler = ModalityPairBatchSampler(
            dataset, batch_size=batch_size, shuffle=shuffle, seed=seed,
            singleton_policy=singleton_policy,
        )
        return DataLoader(
            dataset, batch_sampler=sampler, num_workers=num_workers,
            pin_memory=pin_memory, collate_fn=collate, persistent_workers=False,
        )
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        pin_memory=pin_memory, collate_fn=collate, generator=generator,
        persistent_workers=False,
    )
