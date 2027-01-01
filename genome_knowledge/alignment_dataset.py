from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Iterable, Mapping

from .alignment import GraphAlignmentPair


DEFAULT_SPLITS = ("train", "validation", "test")


@dataclass(frozen=True)
class AlignmentDatasetExample:
    """One split-assigned, evidence-backed positive alignment example."""

    example_id: str
    split: str
    pair: Mapping[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "example_id": self.example_id,
            "split": self.split,
            "pair": dict(self.pair),
        }


@dataclass(frozen=True)
class AlignmentDataset:
    """Deterministic JSONL-ready collection of alignment examples."""

    examples: tuple[AlignmentDatasetExample, ...]

    @property
    def split_counts(self) -> dict[str, int]:
        counts = {split: 0 for split in DEFAULT_SPLITS}
        for example in self.examples:
            counts[example.split] = counts.get(example.split, 0) + 1
        return counts

    def to_jsonl(self) -> str:
        return "\n".join(
            json.dumps(
                example.to_dict(),
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            for example in self.examples
        ) + ("\n" if self.examples else "")


def _canonical_json(payload: Mapping[str, object]) -> str:
    return json.dumps(
        payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )


def build_alignment_dataset(
    pairs: Iterable[GraphAlignmentPair],
    *,
    record_splits: Mapping[str, str] | None = None,
    allowed_splits: Iterable[str] = DEFAULT_SPLITS,
) -> AlignmentDataset:
    """Create a deterministic, split-safe positive-pair dataset.

    Every record must resolve to one allowed split. A pair's embedded split
    must agree with any supplied record-level assignments. If the pair split
    is unknown, record-level assignments must resolve both endpoints to the
    same split. A record appearing in more than one split is rejected.

    This creates metadata examples only; sequence/text loading, tokenization,
    negative sampling, and model training are intentionally out of scope.
    """
    splits = tuple(allowed_splits)
    if not splits or any(not isinstance(item, str) or not item.strip() for item in splits):
        raise ValueError("allowed_splits must contain non-empty strings.")
    if len(set(splits)) != len(splits):
        raise ValueError("allowed_splits must not contain duplicates.")
    allowed = set(splits)

    assignments = dict(record_splits or {})
    for record_id, split in assignments.items():
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError("record_splits keys must be non-empty record IDs.")
        if not isinstance(split, str) or split not in allowed:
            raise ValueError(f"Record '{record_id}' has unsupported split '{split}'.")

    record_ownership: dict[str, str] = {}
    examples_by_id: dict[str, AlignmentDatasetExample] = {}

    for pair in pairs:
        if not isinstance(pair, GraphAlignmentPair):
            raise TypeError("pairs must contain GraphAlignmentPair values.")

        source_id = pair.source_record_id
        target_id = pair.target_record_id
        source_split = assignments.get(source_id)
        target_split = assignments.get(target_id)

        if source_split is not None and target_split is not None and source_split != target_split:
            raise ValueError(
                f"Alignment pair '{source_id}' -> '{target_id}' crosses dataset splits."
            )

        declared = pair.split
        if declared is not None and declared not in allowed:
            raise ValueError(
                f"Pair '{pair.relation_id}' has unsupported split '{declared}'."
            )
        observed = source_split or target_split
        if declared is not None and observed is not None and declared != observed:
            raise ValueError(
                f"Pair split '{declared}' conflicts with record split '{observed}'."
            )
        resolved_split = declared or observed
        if resolved_split is None:
            raise ValueError(
                f"Pair '{source_id}' -> '{target_id}' has no auditable split assignment."
            )

        for record_id in (source_id, target_id):
            previous = record_ownership.setdefault(record_id, resolved_split)
            if previous != resolved_split:
                raise ValueError(
                    f"Record '{record_id}' appears in multiple splits: "
                    f"'{previous}' and '{resolved_split}'."
                )

        pair_payload = pair.to_dict()
        identity_payload = {"split": resolved_split, "pair": pair_payload}
        example_id = hashlib.sha256(
            _canonical_json(identity_payload).encode("utf-8")
        ).hexdigest()
        example = AlignmentDatasetExample(
            example_id=example_id,
            split=resolved_split,
            pair=pair_payload,
        )
        existing = examples_by_id.get(example_id)
        if existing is not None and existing != example:
            raise ValueError(f"Conflicting alignment example ID: {example_id}")
        examples_by_id[example_id] = example

    ordered = tuple(
        examples_by_id[key]
        for key in sorted(
            examples_by_id,
            key=lambda item: (
                examples_by_id[item].split,
                examples_by_id[item].pair["relation_id"],
                examples_by_id[item].pair["source_record_id"],
                examples_by_id[item].pair["target_record_id"],
                item,
            ),
        )
    )
    return AlignmentDataset(examples=ordered)
