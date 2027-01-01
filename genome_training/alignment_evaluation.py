from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch.nn import functional as F

from genome_training.multimodal_alignment import MultimodalAlignmentTrainer


@dataclass(frozen=True)
class AlignmentEvaluationConfig:
    """Controls exact full-split retrieval evaluation."""

    ks: tuple[int, ...] = (1, 5, 10)
    expected_split: str = "test"
    max_candidates_per_group: int = 5000
    require_evidence: bool = True

    def __post_init__(self) -> None:
        if not self.ks or any(
            isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in self.ks
        ):
            raise ValueError("ks must contain positive integers.")
        if tuple(sorted(set(self.ks))) != self.ks:
            raise ValueError("ks must be sorted and unique.")
        if not isinstance(self.expected_split, str) or not self.expected_split.strip():
            raise ValueError("expected_split must be a non-empty string.")
        if self.max_candidates_per_group < 2:
            raise ValueError("max_candidates_per_group must be at least 2.")


class AlignmentRetrievalEvaluator:
    """Exact bidirectional retrieval over the complete held-out alignment split.

    Unlike per-minibatch retrieval diagnostics, this evaluator pools all
    examples for each directed modality pair before ranking candidates. It
    deliberately rejects duplicate endpoints rather than silently treating
    multiple positives as false negatives.
    """

    def __init__(
        self,
        trainer: MultimodalAlignmentTrainer,
        *,
        config: AlignmentEvaluationConfig | None = None,
    ) -> None:
        if not isinstance(trainer, MultimodalAlignmentTrainer):
            raise TypeError("trainer must be a MultimodalAlignmentTrainer.")
        self.trainer = trainer
        self.config = config or AlignmentEvaluationConfig()

    @staticmethod
    def _rank_rows(scores: torch.Tensor) -> torch.Tensor:
        """Return one-based ranks of the diagonal positives with stable ties."""
        positive = scores.diagonal().unsqueeze(1)
        greater = (scores > positive).sum(dim=1)
        row_index = torch.arange(scores.shape[0], device=scores.device)
        columns = torch.arange(scores.shape[1], device=scores.device)
        tied_before = ((scores == positive) & (columns.unsqueeze(0) < row_index.unsqueeze(1))).sum(dim=1)
        return greater + tied_before + 1

    def _validate_metadata(self, key: str, metadata: dict, seen_examples: set[str]) -> tuple[str, str]:
        example_id = metadata.get("example_id")
        source_id = metadata.get("source_record_id")
        target_id = metadata.get("target_record_id")
        if not all(isinstance(value, str) and value for value in (example_id, source_id, target_id)):
            raise ValueError(f"{key}: every test row needs example_id and both record IDs.")
        if example_id in seen_examples:
            raise ValueError(f"{key}: duplicate example_id in evaluation split: {example_id}")
        seen_examples.add(example_id)
        split = metadata.get("split")
        if split != self.config.expected_split:
            raise ValueError(
                f"{key}: expected split {self.config.expected_split!r}, got {split!r}."
            )
        if self.config.require_evidence:
            evidence = metadata.get("evidence")
            if not isinstance(evidence, (list, tuple)) or not evidence:
                raise ValueError(f"{key}: example {example_id!r} has no evidence provenance.")
        if not metadata.get("relation_id") or not metadata.get("relation_type"):
            raise ValueError(f"{key}: example {example_id!r} lacks relation provenance.")
        return source_id, target_id

    def evaluate(self, loader) -> dict:
        """Evaluate all candidates in the configured split, not individual batches."""
        trainer = self.trainer
        modules = trainer._modules()
        previous_modes = [module.training for module in modules]
        grouped: dict[str, dict[str, list]] = {}
        seen_examples: dict[str, set[str]] = {}

        try:
            trainer._mode(False)
            with torch.inference_mode():
                for raw in loader:
                    moved = trainer._move(raw)
                    encoded = trainer.alignment_encoder(moved)
                    for key, pair in encoded.groups.items():
                        state = grouped.setdefault(
                            key, {"source": [], "target": [], "source_ids": [],
                                  "target_ids": [], "example_ids": []}
                        )
                        seen = seen_examples.setdefault(key, set())
                        metadata = list(pair.metadata)
                        source = trainer.objective.projections[pair.source.modality](
                            pair.source.pooled_embedding
                        )
                        target = trainer.objective.projections[pair.target.modality](
                            pair.target.pooled_embedding
                        )
                        source = F.normalize(source.float(), dim=-1)
                        target = F.normalize(target.float(), dim=-1)
                        if source.shape[0] != len(metadata) or target.shape[0] != len(metadata):
                            raise ValueError(f"{key}: encoded batch and metadata lengths differ.")
                        for item in metadata:
                            source_id, target_id = self._validate_metadata(key, item, seen)
                            state["source_ids"].append(source_id)
                            state["target_ids"].append(target_id)
                            state["example_ids"].append(item["example_id"])
                        state["source"].append(source.detach().cpu())
                        state["target"].append(target.detach().cpu())
        finally:
            for module, was_training in zip(modules, previous_modes):
                module.train(was_training)

        if not grouped:
            raise ValueError("Evaluation loader produced no alignment groups.")

        group_results = {}
        total_queries = 0
        metric_sums = {f"recall_at_{k}": 0.0 for k in self.config.ks}
        metric_sums.update({"mrr": 0.0, "mean_rank": 0.0, "median_rank": 0.0,
                            "mean_positive_similarity": 0.0})

        for key in sorted(grouped):
            state = grouped[key]
            source_ids, target_ids = state["source_ids"], state["target_ids"]
            if len(set(source_ids)) != len(source_ids):
                raise ValueError(
                    f"{key}: duplicate source_record_id detected. Exact one-to-one "
                    "retrieval is ambiguous; curate a multi-positive benchmark explicitly."
                )
            if len(set(target_ids)) != len(target_ids):
                raise ValueError(
                    f"{key}: duplicate target_record_id detected. Exact one-to-one "
                    "retrieval is ambiguous; curate a multi-positive benchmark explicitly."
                )
            source = torch.cat(state["source"], dim=0)
            target = torch.cat(state["target"], dim=0)
            count = source.shape[0]
            if count < 2:
                continue
            if count > self.config.max_candidates_per_group:
                raise ValueError(
                    f"{key}: {count} candidates exceed max_candidates_per_group="
                    f"{self.config.max_candidates_per_group}; use a deliberate "
                    "sampled-retrieval protocol or raise the configured limit."
                )
            if source.shape != target.shape:
                raise ValueError(f"{key}: source/target embedding dimensions differ.")
            similarity = source @ target.transpose(0, 1)
            source_to_target_ranks = self._rank_rows(similarity)
            target_to_source_ranks = self._rank_rows(similarity.transpose(0, 1))
            ranks = torch.cat((source_to_target_ranks, target_to_source_ranks)).float()
            positives = similarity.diagonal()
            result = {
                "pairs": count,
                "candidate_count": count,
                "query_count": 2 * count,
                "recall": {
                    str(k): float((ranks <= k).float().mean().item())
                    for k in self.config.ks
                },
                "mrr": float(ranks.reciprocal().mean().item()),
                "mean_rank": float(ranks.mean().item()),
                "median_rank": float(ranks.median().item()),
                "mean_positive_similarity": float(positives.mean().item()),
            }
            group_results[key] = result
            total_queries += 2 * count
            for k in self.config.ks:
                metric_sums[f"recall_at_{k}"] += result["recall"][str(k)] * 2 * count
            for name in ("mrr", "mean_rank", "median_rank"):
                metric_sums[name] += result[name] * 2 * count
            metric_sums["mean_positive_similarity"] += result["mean_positive_similarity"] * count

        if not group_results:
            raise ValueError("No directed modality group contains at least two test pairs.")

        micro = {
            name: value / (total_queries if name != "mean_positive_similarity" else total_queries / 2)
            for name, value in metric_sums.items()
        }
        macro = {
            f"recall_at_{k}": sum(item["recall"][str(k)] for item in group_results.values()) / len(group_results)
            for k in self.config.ks
        }
        for name in ("mrr", "mean_rank", "median_rank", "mean_positive_similarity"):
            macro[name] = sum(item[name] for item in group_results.values()) / len(group_results)

        return {
            "split": self.config.expected_split,
            "candidate_protocol": "exact_full_split_per_directed_modality_pair",
            "directionality": "source_to_target_and_target_to_source",
            "groups": group_results,
            "overall": {
                "pairs": sum(item["pairs"] for item in group_results.values()),
                "queries": total_queries,
                "micro": micro,
                "macro": macro,
            },
            "limitations": [
                "One-to-one retrieval only; duplicate endpoints are rejected.",
                "Candidates are restricted to each directed modality-pair group.",
                "Scores are not comparable across separately trained checkpoints unless the same test protocol is used.",
            ],
        }
