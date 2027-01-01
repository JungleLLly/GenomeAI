# V3 Phase 3.1 — Unified Multimodal Encoder Interface

## Goal

Define one stable representation contract for DNA, RNA, protein, and BioTextGPT
without changing their tokenizer, model architecture, pretrained weights,
training objective, or existing forward return values.

## Contract

`EncoderOutput` contains:

- `modality`: dna, rna, protein, or text.
- `token_embeddings`: contextual representations shaped
  `[batch, sequence, hidden]`.
- `attention_mask`: boolean mask shaped `[batch, sequence]`, True for
  valid tokens.
- `pooled_embedding`: masked-mean sequence representation shaped
  `[batch, hidden]`.

All adapters expose `encode(input_ids, attention_mask=None)`. DNA, RNA,
and protein use bidirectional contextual encoders. BioTextGPT uses its
existing causal decoder blocks, so its returned text representations remain
causally contextualized.

## Model compatibility

The sequence models add an `encode` method that returns the final Transformer
hidden states before the MLM head. Their existing `forward` methods continue
to return the same logits/loss dictionaries.

BioTextGPT adds `encode` for final hidden states before the language-model
head. Its existing `forward` tuple and causal next-token objective remain
unchanged.

No projection layer is introduced in this phase. The interface exposes each
model's native hidden dimension; Phase 3.2 will define learned projections
into a shared fusion dimension.

## Validation

```powershell
python -m compileall .\\genome_models .\\src\\genomegpt .\\tests\\test_multimodal_encoder_interface.py
python -m unittest discover -s tests -p "test_multimodal_encoder_interface.py" -v
python -m unittest discover -s tests -p "test_dna_model.py" -v
python -m unittest discover -s tests -p "test_protein_model.py" -v
python -m unittest discover -s tests -p "test_rna_model.py" -v
python -m unittest discover -s tests -v
```

The tests validate shape and mask contracts, masked mean pooling, all four
adapters, and preservation of the text causal-LM forward contract.
