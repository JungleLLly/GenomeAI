from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from genome_models.protein.config import ProteinConfig


class ProteinEmbeddings(nn.Module):
    def __init__(self, config: ProteinConfig):
        super().__init__()
        self.token_embeddings = nn.Embedding(
            config.vocab_size,
            config.d_model,
            padding_idx=config.pad_token_id,
        )
        self.position_embeddings = nn.Embedding(config.max_length, config.d_model)
        self.layer_norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length = input_ids.shape
        positions = torch.arange(
            sequence_length,
            device=input_ids.device,
        ).unsqueeze(0).expand(batch_size, -1)
        hidden_states = (
            self.token_embeddings(input_ids) + self.position_embeddings(positions)
        )
        return self.dropout(self.layer_norm(hidden_states))


class ProteinMLMHead(nn.Module):
    def __init__(self, config: ProteinConfig):
        super().__init__()
        self.dense = nn.Linear(config.d_model, config.d_model)
        self.activation = nn.GELU()
        self.layer_norm = nn.LayerNorm(config.d_model, eps=config.layer_norm_eps)
        self.decoder = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.bias = nn.Parameter(torch.zeros(config.vocab_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = self.layer_norm(self.activation(self.dense(hidden_states)))
        return self.decoder(hidden_states) + self.bias


class ProteinTransformer(nn.Module):
    """Bidirectional amino-acid Transformer encoder with an MLM head."""

    def __init__(self, config: ProteinConfig | None = None):
        super().__init__()
        self.config = config or ProteinConfig()
        self.embeddings = ProteinEmbeddings(self.config)
        layer = nn.TransformerEncoderLayer(
            d_model=self.config.d_model,
            nhead=self.config.num_heads,
            dim_feedforward=self.config.dim_feedforward,
            dropout=self.config.dropout,
            activation=self.config.activation,
            batch_first=True,
            norm_first=self.config.norm_first,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=self.config.num_layers,
            norm=nn.LayerNorm(
                self.config.d_model,
                eps=self.config.layer_norm_eps,
            ),
            enable_nested_tensor=False,
        )
        self.mlm_head = ProteinMLMHead(self.config)
        self.apply(self._initialize_weights)
        if self.config.tie_weights:
            self.mlm_head.decoder.weight = self.embeddings.token_embeddings.weight
        with torch.no_grad():
            self.embeddings.token_embeddings.weight[
                self.config.pad_token_id
            ].zero_()

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.MultiheadAttention):
            if module.in_proj_weight is not None:
                nn.init.xavier_uniform_(module.in_proj_weight)
            if module.in_proj_bias is not None:
                nn.init.zeros_(module.in_proj_bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return contextual residue representations without the MLM head."""
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence_length].")
        if input_ids.shape[1] > self.config.max_length:
            raise ValueError("Input sequence exceeds configured max_length.")
        if input_ids.numel() and (
            input_ids.min().item() < 0
            or input_ids.max().item() >= self.config.vocab_size
        ):
            raise ValueError("input_ids contain token IDs outside vocabulary.")
        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.pad_token_id)
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask shape must match input_ids.")
        attention_mask = attention_mask.bool()
        if not attention_mask.any(dim=1).all():
            raise ValueError("Every sequence must contain at least one active token.")
        hidden_states = self.embeddings(input_ids)
        return self.encoder(hidden_states, src_key_padding_mask=~attention_mask)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence_length].")
        batch_size, sequence_length = input_ids.shape
        if sequence_length > self.config.max_length:
            raise ValueError(
                f"Input length {sequence_length} exceeds max_length "
                f"{self.config.max_length}."
            )
        if input_ids.numel() and (
            input_ids.min().item() < 0
            or input_ids.max().item() >= self.config.vocab_size
        ):
            raise ValueError("input_ids contain token IDs outside vocabulary.")
        if attention_mask is None:
            attention_mask = input_ids.ne(self.config.pad_token_id)
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask shape must match input_ids.")
        attention_mask = attention_mask.bool()
        if not attention_mask.any(dim=1).all():
            raise ValueError("Every sequence must contain at least one active token.")
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels shape must match input_ids.")
            valid_labels = labels.ne(-100)
            if valid_labels.any():
                selected = labels[valid_labels]
                if (
                    selected.min().item() < 0
                    or selected.max().item() >= self.config.vocab_size
                ):
                    raise ValueError("MLM labels contain invalid token IDs.")

        hidden_states = self.encode(input_ids, attention_mask)
        logits = self.mlm_head(hidden_states)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size),
                labels.reshape(-1),
                ignore_index=-100,
            )
        return {"logits": logits, "loss": loss}
