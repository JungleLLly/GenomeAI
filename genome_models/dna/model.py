from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from genome_models.dna.config import DNAConfig


class DNAEmbeddings(nn.Module):
    """Token and positional embeddings for DNA k-mers."""

    def __init__(self, config: DNAConfig):
        super().__init__()

        self.token_embeddings = nn.Embedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.d_model,
            padding_idx=config.pad_token_id,
        )

        self.position_embeddings = nn.Embedding(
            num_embeddings=config.max_length,
            embedding_dim=config.d_model,
        )

        self.layer_norm = nn.LayerNorm(
            config.d_model,
            eps=config.layer_norm_eps,
        )

        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:

        batch_size, sequence_length = input_ids.shape

        positions = torch.arange(
            sequence_length,
            device=input_ids.device,
        ).unsqueeze(0).expand(batch_size, -1)

        token_embeddings = self.token_embeddings(input_ids)

        position_embeddings = self.position_embeddings(
            positions
        )

        hidden_states = (
            token_embeddings + position_embeddings
        )

        hidden_states = self.layer_norm(hidden_states)

        hidden_states = self.dropout(hidden_states)

        return hidden_states


class DNAMLMHead(nn.Module):
    """Masked language modeling prediction head."""

    def __init__(self, config: DNAConfig):
        super().__init__()

        self.dense = nn.Linear(
            config.d_model,
            config.d_model,
        )

        self.activation = nn.GELU()

        self.layer_norm = nn.LayerNorm(
            config.d_model,
            eps=config.layer_norm_eps,
        )

        self.decoder = nn.Linear(
            config.d_model,
            config.vocab_size,
            bias=False,
        )

        self.bias = nn.Parameter(
            torch.zeros(config.vocab_size)
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:

        hidden_states = self.dense(hidden_states)

        hidden_states = self.activation(hidden_states)

        hidden_states = self.layer_norm(hidden_states)

        logits = self.decoder(hidden_states) + self.bias

        return logits


class DNATransformer(nn.Module):
    """
    Bidirectional DNA Transformer Encoder.

    Input:
        input_ids:      [batch_size, sequence_length]
        attention_mask: [batch_size, sequence_length]
        labels:         [batch_size, sequence_length]

    Output:
        {
            "logits": [batch_size, sequence_length, vocab_size],
            "loss": scalar or None
        }
    """

    def __init__(
        self,
        config: DNAConfig | None = None,
    ):
        super().__init__()

        self.config = config or DNAConfig()

        self.embeddings = DNAEmbeddings(self.config)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.config.d_model,
            nhead=self.config.num_heads,
            dim_feedforward=self.config.dim_feedforward,
            dropout=self.config.dropout,
            activation=self.config.activation,
            batch_first=True,
            norm_first=self.config.norm_first,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=self.config.num_layers,
            norm=nn.LayerNorm(
                self.config.d_model,
                eps=self.config.layer_norm_eps,
            ),
            enable_nested_tensor=False,
        )

        self.mlm_head = DNAMLMHead(self.config)

        self.apply(self._initialize_weights)

        if self.config.tie_weights:
            self.mlm_head.decoder.weight = (
                self.embeddings.token_embeddings.weight
            )

        self._initialize_special_embeddings()

    def _initialize_weights(self, module: nn.Module) -> None:

        if isinstance(module, nn.Linear):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.MultiheadAttention):

            if module.in_proj_weight is not None:
                nn.init.xavier_uniform_(module.in_proj_weight)

            if module.in_proj_bias is not None:
                nn.init.zeros_(module.in_proj_bias)

        elif isinstance(module, nn.Embedding):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02,
            )

        elif isinstance(module, nn.LayerNorm):

            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def _initialize_special_embeddings(self) -> None:

        with torch.no_grad():

            self.embeddings.token_embeddings.weight[
                self.config.pad_token_id
            ].zero_()

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return contextual token representations without applying the MLM head."""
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
            raise ValueError(
                "input_ids must have shape [batch, sequence_length]."
            )

        batch_size, sequence_length = input_ids.shape

        if sequence_length > self.config.max_length:
            raise ValueError(
                f"Input length {sequence_length} exceeds "
                f"max_length {self.config.max_length}."
            )

        if input_ids.numel() > 0:
            if (
                input_ids.min().item() < 0
                or input_ids.max().item() >= self.config.vocab_size
            ):
                raise ValueError(
                    "input_ids contain token IDs outside vocabulary."
                )

        if attention_mask is None:
            attention_mask = input_ids.ne(
                self.config.pad_token_id
            )

        if attention_mask.shape != input_ids.shape:
            raise ValueError(
                "attention_mask shape must match input_ids."
            )

        attention_mask = attention_mask.bool()

        if not attention_mask.any(dim=1).all():
            raise ValueError(
                "Every sequence must contain at least one active token."
            )

        if labels is not None:

            if labels.shape != input_ids.shape:
                raise ValueError(
                    "labels shape must match input_ids."
                )

            valid_labels = labels.ne(-100)

            if valid_labels.any():

                selected_labels = labels[valid_labels]

                if (
                    selected_labels.min().item() < 0
                    or selected_labels.max().item()
                    >= self.config.vocab_size
                ):
                    raise ValueError(
                        "MLM labels contain invalid token IDs."
                    )

        hidden_states = self.encode(input_ids, attention_mask)
        logits = self.mlm_head(hidden_states)

        loss = None

        if labels is not None:

            loss = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size),
                labels.reshape(-1),
                ignore_index=-100,
            )

        return {
            "logits": logits,
            "loss": loss,
        }

    def count_parameters(
        self,
        trainable_only: bool = False,
    ) -> int:

        return sum(
            parameter.numel()
            for parameter in self.parameters()
            if (
                parameter.requires_grad
                or not trainable_only
            )
        )

    def parameter_summary(self) -> dict[str, int]:

        total = self.count_parameters()

        trainable = self.count_parameters(
            trainable_only=True
        )

        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "non_trainable_parameters": total - trainable,
        }