from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import torch

from genome_models.interfaces import EncoderOutput, Modality, MultimodalEncoder, masked_mean_pool
from genome_models.fusion import CrossModalFusion


@dataclass(frozen=True)
class EncodedAlignmentPair:
    """Encoded source/target sides for one directed modality-pair group."""

    source: EncoderOutput
    target: EncoderOutput
    metadata: tuple[dict, ...]

    def __post_init__(self) -> None:
        if self.source.token_embeddings.shape[0] != self.target.token_embeddings.shape[0]:
            raise ValueError("Source and target encodings must have the same batch size.")
        if len(self.metadata) != self.source.token_embeddings.shape[0]:
            raise ValueError("Metadata count must match the encoded batch size.")


@dataclass(frozen=True)
class EncodedAlignmentBatch:
    """All directed modality-pair groups produced by one alignment batch."""

    groups: Mapping[str, EncodedAlignmentPair]

    @property
    def group_keys(self) -> tuple[str, ...]:
        return tuple(sorted(self.groups))


class MultimodalAlignmentEncoder:
    """Encode aligned modality pairs, optionally applying trainable cross-modal fusion.

    When fusion is enabled, each pair is jointly contextualized by CrossModalFusion.
    The fused token stream is split back into modality-specific views so the
    existing symmetric contrastive objective can train both encoders and fusion.
    """

    def __init__(
        self,
        encoders: Mapping[Modality, MultimodalEncoder],
        *,
        fusion: CrossModalFusion | None = None,
    ) -> None:
        if not isinstance(encoders, Mapping) or not encoders:
            raise ValueError("encoders must be a non-empty modality mapping.")
        normalized: dict[str, MultimodalEncoder] = {}
        supported = {"dna", "rna", "protein", "text"}
        for key, encoder in encoders.items():
            modality = str(key)
            if modality not in supported:
                raise ValueError(f"Unsupported modality: {modality!r}.")
            if modality in normalized:
                raise ValueError(f"Duplicate encoder for modality {modality!r}.")
            if getattr(encoder, "modality", None) != modality:
                raise ValueError(
                    f"Encoder registered as {modality!r} must declare the same modality."
                )
            if not callable(getattr(encoder, "encode", None)):
                raise TypeError(f"Encoder for {modality!r} must expose encode().")
            normalized[modality] = encoder
        if fusion is not None and not isinstance(fusion, CrossModalFusion):
            raise TypeError("fusion must be a CrossModalFusion module or None.")
        self.encoders = normalized
        self.fusion = fusion

    @staticmethod
    def _validate_side(
        group: Mapping[str, object],
        *,
        side: str,
        modality: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ids = group.get(f"{side}_input_ids")
        mask = group.get(f"{side}_attention_mask")
        if not isinstance(ids, torch.Tensor) or ids.ndim != 2:
            raise ValueError(f"{side}_input_ids must be a rank-2 tensor.")
        if ids.dtype != torch.long:
            raise TypeError(f"{side}_input_ids must use torch.long.")
        if not isinstance(mask, torch.Tensor) or mask.shape != ids.shape:
            raise ValueError(f"{side}_attention_mask must match {side}_input_ids.")
        if mask.dtype != torch.bool:
            raise TypeError(f"{side}_attention_mask must use torch.bool.")
        if not mask.any(dim=1).all():
            raise ValueError(f"Every {side} {modality} sequence must contain an active token.")
        if ids.device != mask.device:
            raise ValueError(f"{side} input IDs and attention mask must share a device.")
        return ids, mask

    def __call__(self, batch: Mapping[str, object]) -> EncodedAlignmentBatch:
        if not isinstance(batch, Mapping):
            raise TypeError("batch must be a mapping returned by alignment_pair_collate().")
        groups = batch.get("groups")
        if not isinstance(groups, Mapping) or not groups:
            raise ValueError("batch must contain a non-empty 'groups' mapping.")

        encoded_groups: dict[str, EncodedAlignmentPair] = {}
        for key in sorted(groups):
            group = groups[key]
            if not isinstance(group, Mapping):
                raise TypeError(f"Alignment group {key!r} must be a mapping.")
            source_modality = group.get("source_modality")
            target_modality = group.get("target_modality")
            if source_modality not in self.encoders:
                raise ValueError(f"No encoder configured for source modality {source_modality!r}.")
            if target_modality not in self.encoders:
                raise ValueError(f"No encoder configured for target modality {target_modality!r}.")

            source_ids, source_mask = self._validate_side(
                group, side="source", modality=str(source_modality)
            )
            target_ids, target_mask = self._validate_side(
                group, side="target", modality=str(target_modality)
            )
            if source_ids.shape[0] != target_ids.shape[0]:
                raise ValueError(f"Source and target batch sizes differ in group {key!r}.")

            metadata = group.get("metadata")
            if not isinstance(metadata, (list, tuple)) or len(metadata) != source_ids.shape[0]:
                raise ValueError(f"Group {key!r} metadata must match its batch size.")

            source_output = self.encoders[str(source_modality)].encode(source_ids, source_mask)
            target_output = self.encoders[str(target_modality)].encode(target_ids, target_mask)
            if source_output.modality != source_modality:
                raise ValueError("Source encoder returned an output for the wrong modality.")
            if target_output.modality != target_modality:
                raise ValueError("Target encoder returned an output for the wrong modality.")
            if source_output.token_embeddings.device != target_output.token_embeddings.device:
                raise ValueError("Source and target encoder outputs must share a device.")

            if self.fusion is not None:
                fused = self.fusion({
                    str(source_modality): source_output,
                    str(target_modality): target_output,
                })
                fused_outputs: dict[str, EncoderOutput] = {}
                for modality in (str(source_modality), str(target_modality)):
                    modality_index = fused.modalities.index(modality)
                    positions = fused.modality_ids.eq(modality_index)
                    tokens = fused.token_embeddings[:, positions, :]
                    mask = fused.attention_mask[:, positions]
                    fused_outputs[modality] = EncoderOutput(
                        modality=modality,
                        token_embeddings=tokens,
                        attention_mask=mask,
                        pooled_embedding=masked_mean_pool(tokens, mask),
                    )
                source_output = fused_outputs[str(source_modality)]
                target_output = fused_outputs[str(target_modality)]

            encoded_groups[str(key)] = EncodedAlignmentPair(
                source=source_output,
                target=target_output,
                metadata=tuple(dict(item) for item in metadata),
            )
        return EncodedAlignmentBatch(groups=encoded_groups)
