# 03 — Model Architecture

## 1. V1: BioTextGPT

A compact decoder-only Transformer is selected because it is straightforward to implement and inspect in PyTorch.

### Initial configuration

| Parameter | Value |
|---|---:|
| vocabulary | 100,000 (set from the tokenizer) |
| context length | 512 |
| hidden dimension | 384 |
| Transformer layers | 6 |
| attention heads | 6 |
| head dimension | 64 |
| FFN dimension | 4 × hidden (GELU) |
| normalization | Pre-LayerNorm in starter |
| position | learned positional embedding in starter |
| attention | causal scaled dot-product attention |
| dropout | 0.1 |
| objective | next-token cross entropy |
| weight tying | enabled |

The implementation uses PyTorch scaled dot-product attention where available. Learned positional embeddings are used in this first educational implementation to keep the code compact and easy to inspect. RoPE/RMSNorm/SwiGLU can be introduced as a later controlled experiment.

Parameter count depends on vocabulary size and weight tying. The target is a small model in the tens-of-millions range, not a fixed exact count.

## 2. Why not a DNA tokenizer in V1?

DNA uses a small alphabet and biological sequence structure. Its tokenization, context scale, objectives and evaluation differ from biomedical prose. Mixing FASTA records into the text tokenizer would create a poorly controlled training task.

V2 should compare character-level, overlapping k-mer and other sequence tokenization approaches, and should use sequence-specific train/validation splits.

## 3. V1 input representation

- Train a byte-level BPE tokenizer on the permitted V1 text corpus.
- Store the tokenizer JSON with every checkpoint.
- Tokenize documents independently in bounded batches.
- Split documents into train/validation sets before packing tokens to avoid document leakage.
- Use fixed-length causal blocks with shifted labels.

## 4. Training objective

For token sequence `x[0...T-1]`, the model predicts the next token:

`loss = CrossEntropy(logits[:, :-1], input_ids[:, 1:])`

The attention mask is causal, so a position cannot attend to future tokens.

## 5. Hardware strategy

Target device: Windows 11, RTX 5060 Laptop GPU, 8 GB VRAM, 16 GB system RAM.

Start conservatively:

- micro-batch 1
- gradient accumulation 8
- context 512
- mixed precision when supported
- gradient clipping
- gradient checkpointing
- DataLoader workers 0 on Windows

Profile actual memory. Model weights alone do not determine training memory; gradients, optimizer states and activations also consume VRAM.

## 6. V2: DNA-GPT (separate model)

V2 is a separate sequence model. Initial experiments should compare:

- character-level DNA: A/C/G/T/N
- overlapping k-mer tokens
- reverse-complement augmentation only for tasks where strand symmetry is valid
- masked-token prediction for representation learning
- sequence classification heads for clearly defined tasks

For long genomic contexts, quadratic attention becomes expensive. Begin with short windows and measure performance before exploring long-context architectures.

## 7. V3: multimodal integration

Only after independent modality baselines:

- text encoder
- DNA encoder
- RNA/transcript encoder
- protein encoder
- expression/tabular encoder
- shared entity IDs and provenance
- cross-modal alignment or fusion
- task-specific heads

A knowledge graph and retrieval layer can provide explicit evidence and database provenance; they are not substitutes for validated sequence models.
