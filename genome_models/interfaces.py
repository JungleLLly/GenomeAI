from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol, runtime_checkable

import torch
from torch import nn


Modality = Literal["dna", "rna", "protein", "text"]


@dataclass(frozen=True)
class EncoderOutput:
    """Stable representation contract shared by all GenomeAI modalities.

    token_embeddings: [batch, sequence, hidden]
    attention_mask: [batch, sequence], True for valid tokens
    pooled_embedding: [batch, hidden], masked mean over valid tokens
    """
    modality: Modality
    token_embeddings: torch.Tensor
    attention_mask: torch.Tensor
    pooled_embedding: torch.Tensor

    def __post_init__(self) -> None:
        if self.token_embeddings.ndim != 3:
            raise ValueError("token_embeddings must have shape [batch, sequence, hidden].")
        expected = self.token_embeddings.shape[:2]
        if self.attention_mask.shape != expected:
            raise ValueError("attention_mask must match token_embeddings batch and sequence dimensions.")
        if self.pooled_embedding.shape != (
            self.token_embeddings.shape[0], self.token_embeddings.shape[2]
        ):
            raise ValueError("pooled_embedding must have shape [batch, hidden].")
        if self.attention_mask.dtype != torch.bool:
            raise TypeError("attention_mask must use torch.bool.")


@runtime_checkable
class MultimodalEncoder(Protocol):
    modality: Modality

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> EncoderOutput: ...


def masked_mean_pool(
    token_embeddings: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    if token_embeddings.ndim != 3:
        raise ValueError("token_embeddings must be rank 3.")
    if attention_mask.shape != token_embeddings.shape[:2]:
        raise ValueError("attention_mask shape must match token embeddings.")
    mask = attention_mask.to(device=token_embeddings.device, dtype=token_embeddings.dtype)
    denominator = mask.sum(dim=1, keepdim=True).clamp_min(1)
    return (token_embeddings * mask.unsqueeze(-1)).sum(dim=1) / denominator


class _BaseEncoderAdapter:
    modality: Modality

    def __init__(self, model: nn.Module, pad_token_id: int | None = None):
        if not callable(getattr(model, "encode", None)):
            raise TypeError("Wrapped model must expose encode(input_ids, ...).")
        self.model = model
        self.pad_token_id = pad_token_id

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> EncoderOutput:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence].")
        if attention_mask is None:
            if self.pad_token_id is None:
                attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
            else:
                attention_mask = input_ids.ne(self.pad_token_id)
        else:
            if attention_mask.shape != input_ids.shape:
                raise ValueError("attention_mask shape must match input_ids.")
            attention_mask = attention_mask.bool()

        if not attention_mask.any(dim=1).all():
            raise ValueError("Every sequence must contain at least one active token.")

        if self.modality == "text":
            token_embeddings = self.model.encode(input_ids)
        else:
            token_embeddings = self.model.encode(input_ids, attention_mask)

        if token_embeddings.ndim != 3:
            raise ValueError("Underlying encoder must return [batch, sequence, hidden].")
        pooled = masked_mean_pool(token_embeddings, attention_mask)
        return EncoderOutput(
            modality=self.modality,
            token_embeddings=token_embeddings,
            attention_mask=attention_mask,
            pooled_embedding=pooled,
        )


class DNAEncoderAdapter(_BaseEncoderAdapter):
    modality: Modality = "dna"


class RNAEncoderAdapter(_BaseEncoderAdapter):
    modality: Modality = "rna"


class ProteinEncoderAdapter(_BaseEncoderAdapter):
    modality: Modality = "protein"


class TextEncoderAdapter(_BaseEncoderAdapter):
    modality: Modality = "text"
