# V3 Phase 3.6.4 — Multimodal Encoder Joint Invocation

## Purpose

Route each directed modality-pair group from the Phase 3.6.3 alignment
dataloader through the correct source and target encoders. Keep the two
encoded sides separate, preserve masks and example metadata, and retain
autograd so Phase 3.6.5 can construct a contrastive objective.

## API

```python
from genome_models.alignment import MultimodalAlignmentEncoder
from genome_models.interfaces import (
    DNAEncoderAdapter, RNAEncoderAdapter,
    ProteinEncoderAdapter, TextEncoderAdapter,
)

alignment_encoder = MultimodalAlignmentEncoder({
    "dna": DNAEncoderAdapter(dna_model, pad_token_id=0),
    "rna": RNAEncoderAdapter(rna_model, pad_token_id=0),
    "protein": ProteinEncoderAdapter(protein_model, pad_token_id=0),
    "text": TextEncoderAdapter(text_model, pad_token_id=0),
})

for batch in alignment_loader:
    encoded = alignment_encoder(batch)
    for pair_key, pair in encoded.groups.items():
        source_vectors = pair.source.pooled_embedding
        target_vectors = pair.target.pooled_embedding
        # Pass vectors and pair.metadata to the next alignment objective.
```

## Contracts and safeguards

- Each collated group is routed by its explicit source and target modality.
- Each side uses its own modality-specific tokenizer IDs, attention mask,
  and encoder; token vocabularies are never mixed.
- Source and target outputs remain separate and include token embeddings,
  boolean masks, and masked-mean pooled embeddings.
- Evidence and relation metadata remain attached in original batch order.
- Missing encoders, invalid tensor ranks/dtypes, all-padding rows, batch-size
  mismatches, and metadata-count mismatches are rejected.
- Encoder calls remain in the autograd graph. This layer does not freeze
  encoders, move tensors/devices, or change model train/eval modes.

## Explicit exclusions

This phase does not fuse source and target streams, sample negatives,
calculate contrastive loss, optimize parameters, save checkpoints, or run
evaluation. Those belong to Phases 3.6.5 and 3.6.6.

## PowerShell validation

```powershell
python -m compileall .\genome_models .\tests\test_multimodal_alignment_encoder.py
python -m unittest discover -s tests -p "test_multimodal_alignment_encoder.py" -v
python -m unittest discover -s tests -v
git status
```
