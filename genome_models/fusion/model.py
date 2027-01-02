from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn

from genome_models.fusion.config import FusionConfig


MODALITIES = ("text", "dna", "rna", "protein")


class MultimodalFusionModel(nn.Module):
    """Fuse token-level representations from independently pretrained encoders.

    Each supplied encoder must expose encode(input_ids, ...) and return
    [batch, sequence, hidden]. Text encoders may accept only input_ids;
    sequence encoders receive attention_mask as a second argument.

    Inputs are a mapping such as:
        {"dna": {"input_ids": ..., "attention_mask": ...}, "text": {...}}

    A modality may be omitted entirely. Within a supplied modality, individual
    samples may be absent by providing an all-false attention-mask row.
    """

    def __init__(
        self,
        encoders: Mapping[str, nn.Module],
        config: FusionConfig,
        text_encoder_accepts_attention_mask: bool = False,
        freeze_encoders: bool = False,
    ) -> None:
        super().__init__()
        unknown = set(encoders) - set(MODALITIES)
        if unknown:
            raise ValueError(f"Unsupported modalities: {sorted(unknown)}")
        if not encoders:
            raise ValueError("At least one modality encoder must be supplied.")

        self.config = config
        self.encoders = nn.ModuleDict(dict(encoders))
        self.text_encoder_accepts_attention_mask = text_encoder_accepts_attention_mask
        self.freeze_encoders = freeze_encoders

        missing_dims = set(encoders) - set(config.input_dims)
        if missing_dims:
            raise ValueError(f"Missing input dimensions for: {sorted(missing_dims)}")

        self.projections = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(config.input_dims[name], config.fusion_dim),
                nn.LayerNorm(config.fusion_dim),
            )
            for name in encoders
        })
        self.modality_embeddings = nn.ParameterDict({
            name: nn.Parameter(torch.empty(config.fusion_dim))
            for name in encoders
        })
        for embedding in self.modality_embeddings.values():
            nn.init.normal_(embedding, mean=0.0, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=config.fusion_dim,
            nhead=config.num_heads,
            dim_feedforward=config.dim_feedforward,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion_encoder = nn.TransformerEncoder(
            layer,
            num_layers=config.num_layers,
            norm=nn.LayerNorm(config.fusion_dim),
            enable_nested_tensor=False,
        )
        self.output_norm = nn.LayerNorm(config.fusion_dim)

        if freeze_encoders:
            for encoder in self.encoders.values():
                for parameter in encoder.parameters():
                    parameter.requires_grad_(False)

    def _encode_modality(
        self,
        name: str,
        encoder: nn.Module,
        batch: Mapping[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if "input_ids" not in batch:
            raise ValueError(f"{name} batch must contain input_ids.")
        input_ids = batch["input_ids"]
        if input_ids.ndim != 2:
            raise ValueError(f"{name}.input_ids must have shape [batch, sequence].")

        attention_mask = batch.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        if attention_mask.shape != input_ids.shape:
            raise ValueError(f"{name}.attention_mask shape must match input_ids.")
        attention_mask = attention_mask.to(device=input_ids.device, dtype=torch.bool)

        active_rows = attention_mask.any(dim=1)
        batch_size, sequence_length = input_ids.shape
        hidden_dim = self.config.input_dims[name]
        hidden = torch.zeros(
            batch_size, sequence_length, hidden_dim,
            device=input_ids.device,
            dtype=next(encoder.parameters()).dtype,
        )

        if active_rows.any():
            selected_ids = input_ids[active_rows]
            selected_mask = attention_mask[active_rows]
            if name == "text" and not self.text_encoder_accepts_attention_mask:
                encoded = encoder.encode(selected_ids)
            else:
                encoded = encoder.encode(selected_ids, selected_mask)
            if not isinstance(encoded, torch.Tensor) or encoded.ndim != 3:
                raise ValueError(f"{name} encoder must return [batch, sequence, hidden] tensor.")
            if encoded.shape[:2] != selected_ids.shape:
                raise ValueError(f"{name} encoder output batch/sequence dimensions do not match input.")
            if encoded.shape[-1] != hidden_dim:
                raise ValueError(
                    f"{name} encoder hidden size {encoded.shape[-1]} "
                    f"does not match configured input dimension {hidden_dim}."
                )
            hidden = hidden.index_copy(0, active_rows.nonzero(as_tuple=False).squeeze(1), encoded)
        return hidden, attention_mask

    def forward(self, modalities: Mapping[str, Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor | dict]:
        if not isinstance(modalities, Mapping) or not modalities:
            raise ValueError("modalities must be a non-empty mapping.")
        unknown = set(modalities) - set(self.encoders)
        if unknown:
            raise ValueError(f"No encoder was configured for modalities: {sorted(unknown)}")

        projected: dict[str, torch.Tensor] = {}
        masks: dict[str, torch.Tensor] = {}
        token_parts = []
        mask_parts = []
        batch_size = None
        device = None

        for name in MODALITIES:
            if name not in modalities:
                continue
            hidden, mask = self._encode_modality(name, self.encoders[name], modalities[name])
            if batch_size is None:
                batch_size, device = hidden.shape[0], hidden.device
            elif hidden.shape[0] != batch_size or hidden.device != device:
                raise ValueError("All supplied modalities must share batch size and device.")
            values = self.projections[name](hidden)
            values = values + self.modality_embeddings[name].view(1, 1, -1)
            values = values * mask.unsqueeze(-1).to(values.dtype)
            projected[name] = values
            masks[name] = mask
            token_parts.append(values)
            mask_parts.append(mask)

        combined_mask = torch.cat(mask_parts, dim=1)
        if not combined_mask.any(dim=1).all():
            raise ValueError("Every sample must contain at least one token in an available modality.")

        combined = torch.cat(token_parts, dim=1)
        fused = self.fusion_encoder(combined, src_key_padding_mask=~combined_mask)
        fused = self.output_norm(fused)
        fused = fused * combined_mask.unsqueeze(-1).to(fused.dtype)

        weights = combined_mask.unsqueeze(-1).to(fused.dtype)
        pooled = (fused * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

        return {
            "last_hidden_state": fused,
            "attention_mask": combined_mask,
            "pooled_output": pooled,
            "modality_outputs": projected,
            "modality_masks": masks,
        }
