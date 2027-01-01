from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

from genome_models.alignment import EncodedAlignmentBatch
from genome_models.interfaces import Modality


@dataclass(frozen=True)
class ContrastiveLossOutput:
    """Loss and diagnostics for the directed alignment groups in one batch."""

    loss: torch.Tensor
    group_losses: Mapping[str, torch.Tensor]
    group_batch_sizes: Mapping[str, int]
    mean_positive_similarity: torch.Tensor


class MultimodalContrastiveLoss(nn.Module):
    """Symmetric in-batch InfoNCE over evidence-backed alignment pairs.

    Each directed group is handled independently: row i on the source side is
    positive only with row i on the target side. Other rows in that same group
    are in-batch negatives. Native modality dimensions are projected into one
    shared space before cosine similarity is computed.

    The module does not create or infer alignment pairs. Pair provenance and
    split assignment must come from the upstream alignment dataset.
    """

    _MODALITIES = ("dna", "rna", "protein", "text")

    def __init__(
        self,
        input_dims: Mapping[Modality | str, int],
        *,
        projection_dim: int = 256,
        temperature: float = 0.07,
        learnable_temperature: bool = True,
        min_temperature: float = 0.01,
        max_temperature: float = 1.0,
    ) -> None:
        super().__init__()
        if not isinstance(input_dims, Mapping) or not input_dims:
            raise ValueError("input_dims must be a non-empty modality mapping.")
        dims: dict[str, int] = {}
        for key, value in input_dims.items():
            modality = str(key)
            if modality not in self._MODALITIES:
                raise ValueError(f"Unsupported modality: {modality!r}.")
            if modality in dims:
                raise ValueError(f"Duplicate input dimension for {modality!r}.")
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"input_dims[{modality!r}] must be a positive integer.")
            dims[modality] = value
        if isinstance(projection_dim, bool) or not isinstance(projection_dim, int) or projection_dim <= 0:
            raise ValueError("projection_dim must be a positive integer.")
        if not (0.0 < min_temperature <= temperature <= max_temperature):
            raise ValueError("Require 0 < min_temperature <= temperature <= max_temperature.")

        self.input_dims = dims
        self.projection_dim = projection_dim
        self.min_temperature = float(min_temperature)
        self.max_temperature = float(max_temperature)
        self.projections = nn.ModuleDict({
            modality: nn.Linear(dimension, projection_dim)
            for modality, dimension in dims.items()
        })
        initial_log_temperature = math.log(float(temperature))
        if learnable_temperature:
            self.log_temperature = nn.Parameter(torch.tensor(initial_log_temperature))
        else:
            self.register_buffer(
                "log_temperature", torch.tensor(initial_log_temperature), persistent=True
            )
        self.learnable_temperature = learnable_temperature

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp().clamp(
            min=self.min_temperature, max=self.max_temperature
        )

    def _project(self, output, expected_modality: str, group_key: str) -> torch.Tensor:
        if output.modality != expected_modality:
            raise ValueError(
                f"Group {group_key!r} expected {expected_modality!r}, "
                f"got {output.modality!r}."
            )
        if expected_modality not in self.projections:
            raise ValueError(f"No projection configured for modality {expected_modality!r}.")
        embeddings = output.pooled_embedding
        if embeddings.ndim != 2:
            raise ValueError("Pooled embeddings must have shape [batch, hidden].")
        if embeddings.shape[-1] != self.input_dims[expected_modality]:
            raise ValueError(
                f"{expected_modality} hidden size mismatch: expected "
                f"{self.input_dims[expected_modality]}, got {embeddings.shape[-1]}."
            )
        if not torch.is_floating_point(embeddings):
            raise TypeError("Pooled embeddings must be floating-point tensors.")
        projected = self.projections[expected_modality](embeddings)
        if not torch.isfinite(projected).all():
            raise ValueError(f"Group {group_key!r} contains non-finite embeddings.")
        return F.normalize(projected, p=2, dim=-1)

    def forward(self, batch: EncodedAlignmentBatch) -> ContrastiveLossOutput:
        if not isinstance(batch, EncodedAlignmentBatch):
            raise TypeError("batch must be an EncodedAlignmentBatch.")
        if not batch.groups:
            raise ValueError("Encoded alignment batch must contain at least one group.")

        losses: dict[str, torch.Tensor] = {}
        sizes: dict[str, int] = {}
        similarities: list[torch.Tensor] = []
        weighted_losses: list[torch.Tensor] = []
        weights: list[int] = []

        for group_key in sorted(batch.groups):
            pair = batch.groups[group_key]
            source_modality = pair.source.modality
            target_modality = pair.target.modality
            source = self._project(pair.source, source_modality, group_key)
            target = self._project(pair.target, target_modality, group_key)
            if source.shape[0] != target.shape[0]:
                raise ValueError(f"Group {group_key!r} source/target batch sizes differ.")
            if source.shape[0] != len(pair.metadata):
                raise ValueError(f"Group {group_key!r} metadata count does not match batch size.")
            if source.device != target.device:
                raise ValueError(f"Group {group_key!r} embeddings must share a device.")
            if source.shape[0] == 0:
                raise ValueError(f"Group {group_key!r} cannot be empty.")

            # Keep similarity logits and cross-entropy in fp32 even when the
            # encoder/projection forward pass uses bf16 or fp16 autocast.
            source_fp32 = source.float()
            target_fp32 = target.float()
            logits = (source_fp32 @ target_fp32.transpose(0, 1)) / self.temperature.float()
            labels = torch.arange(source.shape[0], device=source.device)
            source_to_target = F.cross_entropy(logits, labels)
            target_to_source = F.cross_entropy(logits.transpose(0, 1), labels)
            group_loss = (source_to_target + target_to_source) * 0.5

            losses[group_key] = group_loss
            sizes[group_key] = source.shape[0]
            weighted_losses.append(group_loss * source.shape[0])
            weights.append(source.shape[0])
            similarities.append(logits.diagonal().detach().mean() * self.temperature.detach())

        total = torch.stack(weighted_losses).sum() / sum(weights)
        mean_similarity = torch.stack(similarities).mean()
        return ContrastiveLossOutput(
            loss=total,
            group_losses=losses,
            group_batch_sizes=sizes,
            mean_positive_similarity=mean_similarity,
        )
