# Multimodal Fusion Foundation

The V3 fusion foundation combines token-level representations from the existing
Text, DNA, RNA and Protein encoders. The encoders remain independently defined
and can be loaded from their existing modality checkpoints.

## Contract

- Each encoder exposes `encode(input_ids, ...)` and returns
  `[batch, sequence, hidden_dim]`.
- DNA, RNA and Protein encoders accept `attention_mask` as the second argument.
  The current BioTextGPT encoder accepts only `input_ids`; use the default
  `text_encoder_accepts_attention_mask=False`.
- Every modality has its own projection into `fusion_dim`.
- Projected tokens receive a learned modality embedding and are concatenated
  for bidirectional Transformer fusion.
- A modality key may be omitted from a batch. Individual samples may also omit
  a modality by supplying an all-false attention-mask row.
- Every sample must contain at least one valid token across all supplied
  modalities. All tensors and encoders in a batch must be on the same device.

## Minimal construction

```python
from genome_models.fusion import FusionConfig, MultimodalFusionModel

config = FusionConfig(
    input_dims={
        "text": 512,
        "dna": 256,
        "rna": 256,
        "protein": 256,
    },
    fusion_dim=256,
    num_layers=2,
    num_heads=8,
)

fusion_model = MultimodalFusionModel(
    encoders={
        "text": text_encoder,
        "dna": dna_encoder,
        "rna": rna_encoder,
        "protein": protein_encoder,
    },
    config=config,
)

batch = {
    "text": {"input_ids": text_ids},
    "dna": {"input_ids": dna_ids, "attention_mask": dna_mask},
    "rna": {"input_ids": rna_ids, "attention_mask": rna_mask},
    "protein": {"input_ids": protein_ids, "attention_mask": protein_mask},
}
outputs = fusion_model(batch)
pooled_representation = outputs["pooled_output"]
```

The returned `last_hidden_state` contains the concatenated fused token sequence;
`attention_mask` identifies valid positions; `pooled_output` is the masked
mean of fused tokens. `modality_outputs` exposes each projected modality
sequence for auxiliary objectives.

## Training boundary

This PR establishes the differentiable fusion backbone only. It deliberately
does not prescribe cross-modal positive/negative pair construction, alignment
losses, modality-specific MLM objectives, dataset sampling, or a full training
loop. Those depend on the finalized multimodal batch contract and should be
added as the next training-focused step.
