# V3 Phase 3.2 — Cross-Modal Projection and Fusion

## Goal

Map native DNA, RNA, protein, and text encoder dimensions into one configurable
fusion space, then learn token-level cross-modal interactions. This phase does
not alter the pretrained encoders, their checkpoints, tokenizers, or training
objectives.

## Architecture

Each modality has its own learned linear projection:

`native_hidden_dim[modality] -> fusion_dim`

A learned modality identity vector is added to each projected token. The
projected sequences are concatenated and passed through a Transformer encoder
with padding masks. The result contains fused token representations and a
masked-mean pooled representation.

Default `fusion_dim=512`, `num_layers=2`, and `num_heads=8`. These are
experimental defaults, not empirically optimized values. The fusion dimension
must be divisible by the number of attention heads.

## API

```python
fusion = CrossModalFusion(
    input_dims={"dna": 256, "rna": 256, "protein": 256, "text": 512},
    fusion_dim=512,
    num_layers=2,
    num_heads=8,
)

result = fusion({
    "dna": dna_encoder_output,
    "rna": rna_encoder_output,
    "protein": protein_encoder_output,
    "text": text_encoder_output,
})
```

Inputs are `EncoderOutput` instances. All provided modalities must share
batch size and device. A call may contain a subset of configured modalities.
At least one active token is required for each sample across the supplied
modalities.

## Output

- `token_embeddings`: [batch, total_tokens, fusion_dim]
- `attention_mask`: [batch, total_tokens], boolean
- `pooled_embedding`: [batch, fusion_dim]
- `modality_ids`: modality index for every concatenated token
- `modalities`: ordered modality names represented in this output

## Scope and limitations

This module provides a trainable fusion architecture, not pretrained
cross-modal biological knowledge. Its parameters must be trained on paired or
otherwise biologically aligned multimodal examples. Concatenation order is
canonical (DNA, RNA, protein, text), independent of mapping insertion order.

The existing encoders are not frozen or modified by this module. Their
parameters receive gradients if the caller includes them in the computation
graph; a training script may choose to freeze them explicitly. This PR does not
introduce a multimodal dataset, alignment objective, or trainer.

## Validation

```powershell
python -m compileall .\\genome_models .\\tests\\test_cross_modal_fusion.py
python -m unittest discover -s tests -p "test_cross_modal_fusion.py" -v
python -m unittest discover -s tests -p "test_multimodal_encoder_interface.py" -v
python -m unittest discover -s tests -v
```
