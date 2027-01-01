# V3 Phase 3.6.3 — Multimodal Alignment Input Pipeline

## Purpose

Load the split-safe positive-pair JSONL emitted by Phase 3.6.2, resolve each
referenced record from the unified modality record files, tokenize each side
with its own modality tokenizer, and collate batches without mixing token
vocabularies. This phase does not invoke encoders, calculate a contrastive
loss, sample negatives, or train a model.

## Input contracts

- Alignment JSONL follows the `AlignmentDataset.to_jsonl()` format:
  `example_id`, `split`, and a `pair` containing source/target record IDs,
  modalities, relation metadata, evidence, and qualifiers.
- DNA/RNA/protein source files contain one unified `SequenceRecord` JSON
  object per line.
- Text source files contain one unified `BioTextRecord` JSON object per line.
- Tokenizers are supplied explicitly by modality. No tokenizer is inferred.
- Only records referenced by the selected split are indexed; sequence/text
  payloads are read lazily when examples are requested.

## Python usage

```python
from genome_data import AlignmentPairDataset, create_alignment_dataloader
from genome_models.dna.dataset import DNAKmerTokenizer
from genome_models.rna.dataset import RNAKmerTokenizer
from genome_models.protein.dataset import AminoAcidTokenizer

dataset = AlignmentPairDataset(
    "alignment_train.jsonl",
    record_paths={
        "dna": "dna_records.jsonl",
        "rna": "rna_records.jsonl",
        "protein": "protein_records.jsonl",
        "text": "text_records.jsonl",
    },
    tokenizers={
        "dna": DNAKmerTokenizer(),
        "rna": RNAKmerTokenizer(),
        "protein": AminoAcidTokenizer(),
        # Supply the project's configured biomedical text tokenizer here.
        "text": text_tokenizer,
    },
    split="train",
    max_lengths={"dna": 1024, "rna": 1024, "protein": 1024, "text": 1024},
)
loader = create_alignment_dataloader(dataset, batch_size=8, shuffle=True)
for batch in loader:
    for modality_pair, group in batch["groups"].items():
        # Each group has independent source/target IDs and boolean masks.
        # Route the group to the corresponding modality encoders.
        pass
```

A batch can contain multiple directed modality combinations. The collator
returns one group per combination so each side is encoded with the correct
encoder/tokenizer. Evidence and relation metadata remain attached to each
example in `group["metadata"]`.

## Safeguards and scope

- Split filtering is performed before record indexing; only referenced IDs
  from the requested split are loaded.
- Missing records, duplicate record IDs, duplicate example IDs, modality
  mismatches, missing tokenizer configuration, invalid token IDs, and empty
  tokenized sequences are rejected.
- Padding IDs are read from each tokenizer (`PAD_ID` or `pad_token_id`,
  defaulting to zero); masks are boolean and identify actual tokens.
- Source and target token streams are never concatenated across vocabularies.
- Evidence, qualifiers, relation IDs, and endpoint record IDs are retained.
- No implicit identifier matching, random splitting, negative sampling,
  model execution, or optimization is performed.

## PowerShell validation

```powershell
python -m compileall .\genome_data .\tests\test_alignment_pair_dataset.py
python -m unittest discover -s tests -p "test_alignment_pair_dataset.py" -v
python -m unittest discover -s tests -p "test_alignment_dataset.py" -v
python -m unittest discover -s tests -p "test_graph_alignment.py" -v
python -m unittest discover -s tests -v
git status
```
