# 03 — Model Architecture

## 1. V1: BioTextGPT

A decoder-only Transformer is selected because it is straightforward to implement and inspect in PyTorch.

### Initial configuration

| Parameter | Value |
|---|---:|
| vocabulary | 100,000 (set from the tokenizer) |
| context length | 512 |
| hidden dimension | 1,920 |
| Transformer layers | 6 |
| attention heads | 6 |
| head dimension | 320 |
| FFN dimension | 4 × hidden (GELU) |
| normalization | Pre-LayerNorm in starter |
| position | learned positional embedding in starter |
| attention | causal scaled dot-product attention |
| dropout | 0.1 |
| objective | next-token cross entropy |
| weight tying | enabled |

The implementation uses PyTorch scaled dot-product attention where available. Learned positional embeddings are used in this first educational implementation to keep the code compact and easy to inspect. RoPE/RMSNorm/SwiGLU can be introduced as a later controlled experiment.

With the default 100,000-token vocabulary and tied embeddings, this configuration has approximately 459 million parameters.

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

## 6. V2: DNA and RNA k-mer masked-language models

The V2 sequence baselines are encoder-only, bidirectional Transformers for masked-token representation learning. DNA and RNA use separate models/tokenizers/checkpoints and remain separate from the V1 BPE tokenizer and causal language model.

### Tokenizer and vocabulary

Both tokenizers use `k=6` and `stride=1` by default. Each four-base alphabet maps to base-4 digits (`A=0`, `C=1`, `G=2`, `T=3` for DNA; `A=0`, `C=1`, `G=2`, `U=3` for RNA); each k-mer is encoded as a base-4 integer and shifted by 5 to reserve special IDs:

| ID | Token |
|---:|---|
| 0 | PAD |
| 1 | UNK |
| 2 | MASK |
| 3 | CLS |
| 4 | SEP |
| 5 through 4100 | all 4,096 six-mers |

Thus each modality has `vocab_size = 4**k + 5` (4,101 by default). DNA input is uppercased and U is normalized to T; RNA input is uppercased and T is normalized to U. Any k-mer containing a non-alphabet base becomes UNK. The decoder skips IDs below the ordinary k-mer offset. For overlapping tokens, it merges the shared `k - stride` bases only if they agree; inconsistent overlaps raise `ValueError` rather than silently concatenating a corrupted sequence. With `stride >= k`, decoded k-mers are concatenated without overlap.

### Encoder and prediction head

| Parameter | Default |
|---|---:|
| maximum token window | 1,024 |
| hidden dimension (`d_model`) | 1,024 (DNA); 256 (RNA) |
| encoder layers | 6 |
| attention heads | 8 |
| feed-forward dimension | 1,024 |
| activation | GELU |
| dropout | 0.1 |
| normalization | pre-norm Transformer encoder |
| position representation | learned absolute embeddings |
| input/output token weights | tied |

The current `DNAConfig` default hidden dimension is 1,024 (increased from 256); `RNAConfig` defaults to 256. Hidden dimensions must be divisible by the number of attention heads. These defaults are starting configurations; estimate memory and benchmark on the target hardware before long runs.

The encoder is bidirectional: visible positions may attend to visible positions on either side. The MLM head applies a dense layer, GELU, LayerNorm and a vocabulary projection. Padding positions are excluded with the attention mask. The loss is cross entropy only at label positions; labels equal to `-100` are ignored.

### Span masking and overlap guard

By default, the data pipeline selects roughly 15% of valid k-mer positions in spans with mean length 3. Selected target tokens use the 80% MASK / 10% random valid k-mer / 10% unchanged corruption rule. Unknown tokens are not selected as prediction targets.

With the overlap guard enabled, if a selected target k-mer covers nucleotide bases that are also represented by neighboring k-mers, those neighboring tokens are masked too. They remain labeled `-100`, so only original selected target positions contribute to loss. This reduces direct leakage of the target k-mer's bases through overlapping input tokens.

The JSONL-backed dataset indexes record byte offsets and reads sequences on demand. Long records are divided into windows up to 1,024 tokens; windows shorter than the configured minimum (32 by default) are skipped. Keep train and validation files region-disjoint before windowing.

For long genomic contexts, quadratic attention becomes expensive. Begin with short windows and measure performance before exploring long-context architectures. Reverse-complement augmentation should only be used for tasks where strand symmetry is valid.

## 7. V2: protein amino-acid masked-language model

The protein baseline uses `AminoAcidTokenizer`, a character-level mapping rather than k-mers. Its vocabulary reserves IDs 0–4 for PAD, UNK, MASK, CLS and SEP, followed by the 20 canonical residues and B, Z, J, X, U and O. Invalid FASTA symbols are normalized to X during preparation. Protein sequences are split by accession before chunking, and each residue has one token.

The encoder is a bidirectional Transformer with learned positional embeddings and a tied MLM decoder. By default, it uses `d_model=256`, 6 layers, 8 attention heads and a 1,024-residue window. The masking objective selects 15% of residue tokens with the 80% MASK / 10% random amino acid / 10% unchanged rule. Unlike overlapping nucleotide k-mers, protein residues do not need an overlap guard.

## 8. V3: multimodal integration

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
