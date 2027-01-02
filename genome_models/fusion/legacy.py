from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch
from torch import nn

from genome_models.interfaces import EncoderOutput, Modality, masked_mean_pool


_MODALITIES: tuple[Modality, ...] = ("dna", "rna", "protein", "text")


@dataclass(frozen=True)
class FusionOutput:
    """Fused token-level representation across the supplied modalities.

    token_embeddings: [batch, total_tokens, fusion_dim]
    attention_mask: [batch, total_tokens], True for valid tokens
    pooled_embedding: [batch, fusion_dim]
    modality_ids: [total_tokens], integer modality index per token
    modalities: modalities represented in modality_ids order
    """

    token_embeddings: torch.Tensor
    attention_mask: torch.Tensor
    pooled_embedding: torch.Tensor
    modality_ids: torch.Tensor
    modalities: tuple[Modality, ...]

    def __post_init__(self) -> None:
        if self.token_embeddings.ndim != 3:
            raise ValueError("token_embeddings must have shape [batch, tokens, hidden].")
        batch, token_count, hidden = self.token_embeddings.shape
        if self.attention_mask.shape != (batch, token_count):
            raise ValueError("attention_mask must match fused batch and token dimensions.")
        if self.attention_mask.dtype != torch.bool:
            raise TypeError("attention_mask must use torch.bool.")
        if self.pooled_embedding.shape != (batch, hidden):
            raise ValueError("pooled_embedding must have shape [batch, hidden].")
        if self.modality_ids.shape != (token_count,):
            raise ValueError("modality_ids must contain one ID per fused token.")


class CrossModalFusion(nn.Module):
    """Project native encoder dimensions and perform token-level cross-modal attention.

    The input encoders remain independent and retain their pretrained weights.
    This module learns modality-specific projections into a shared fusion space,
    adds learned modality identity embeddings, concatenates valid/padded token
    streams, and applies Transformer self-attention across all modalities.
    """

    def __init__(
        self,
        input_dims: Mapping[Modality, int],
        fusion_dim: int = 512,
        num_layers: int = 2,
        num_heads: int = 8,
        dim_feedforward: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if not input_dims:
            raise ValueError("input_dims must include at least one modality.")
        unknown = set(input_dims) - set(_MODALITIES)
        if unknown:
            raise ValueError(f"Unsupported modalities: {sorted(unknown)}.")
        for modality, dimension in input_dims.items():
            if not isinstance(dimension, int) or dimension <= 0:
                raise ValueError(f"{modality} input dimension must be a positive integer.")
        if fusion_dim <= 0:
            raise ValueError("fusion_dim must be positive.")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive.")
        if num_heads <= 0 or fusion_dim % num_heads != 0:
            raise ValueError("fusion_dim must be divisible by positive num_heads.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1).")

        self.input_dims = dict(input_dims)
        self.fusion_dim = fusion_dim
        self.modalities = tuple(m for m in _MODALITIES if m in self.input_dims)
        self.projections = nn.ModuleDict({
            modality: nn.Linear(self.input_dims[modality], fusion_dim)
            for modality in self.modalities
        })
        self.modality_embeddings = nn.ParameterDict({
            modality: nn.Parameter(torch.empty(fusion_dim))
            for modality in self.modalities
        })
        for embedding in self.modality_embeddings.values():
            nn.init.normal_(embedding, mean=0.0, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=fusion_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward or fusion_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.fusion_encoder = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(fusion_dim),
        )

    def forward(
        self,
        encoder_outputs: Mapping[Modality, EncoderOutput],
    ) -> FusionOutput:
        if not encoder_outputs:
            raise ValueError("At least one modality output is required.")

        supplied = set(encoder_outputs)
        unsupported = supplied - set(self.modalities)
        if unsupported:
            raise ValueError(
                f"Fusion module was not configured for modalities: {sorted(unsupported)}."
            )

        ordered = [m for m in self.modalities if m in encoder_outputs]
        projected_tokens: list[torch.Tensor] = []
        masks: list[torch.Tensor] = []
        modality_ids: list[torch.Tensor] = []
        batch_size: int | None = None
        device: torch.device | None = None

        for modality_index, modality in enumerate(ordered):
            output = encoder_outputs[modality]
            if output.modality != modality:
                raise ValueError(
                    f"Input key '{modality}' does not match output modality '{output.modality}'."
                )
            if output.token_embeddings.shape[-1] != self.input_dims[modality]:
                raise ValueError(
                    f"{modality} hidden size mismatch: expected {self.input_dims[modality]}, "
                    f"got {output.token_embeddings.shape[-1]}."
                )
            current_batch = output.token_embeddings.shape[0]
            if batch_size is None:
                batch_size = current_batch
                device = output.token_embeddings.device
            elif current_batch != batch_size:
                raise ValueError("All modality outputs must have the same batch size.")
            if output.token_embeddings.device != device:
                raise ValueError("All modality outputs must be on the same device.")
            if output.attention_mask.device != device:
                raise ValueError("Each attention mask must be on the same device as its embeddings.")
            mask = output.attention_mask
            if not mask.any(dim=1).all():
                raise ValueError(f"Every {modality} sequence must contain an active token.")

            tokens = self.projections[modality](output.token_embeddings)
            tokens = tokens + self.modality_embeddings[modality].view(1, 1, -1)
            projected_tokens.append(tokens)
            masks.append(mask)
            modality_ids.append(torch.full(
                (tokens.shape[1],), modality_index, dtype=torch.long, device=device
            ))

        combined_tokens = torch.cat(projected_tokens, dim=1)
        combined_mask = torch.cat(masks, dim=1)
        if not combined_mask.any(dim=1).all():
            raise ValueError("Every sample must contain at least one active token across modalities.")

        fused = self.fusion_encoder(
            combined_tokens,
            src_key_padding_mask=~combined_mask,
        )
        pooled = masked_mean_pool(fused, combined_mask)
        return FusionOutput(
            token_embeddings=fused,
            attention_mask=combined_mask,
            pooled_embedding=pooled,
            modality_ids=torch.cat(modality_ids, dim=0),
            modalities=tuple(ordered),
        )
