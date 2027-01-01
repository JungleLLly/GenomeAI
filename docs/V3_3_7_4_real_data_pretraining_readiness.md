# V3 Phase 3.7.4 — Real-Data Multimodal Pretraining Readiness

## Goal

Establish whether the real four-modality data can enter the Phase 3.7.2
pretraining pipeline without changing source data, guessing biological
identity, leaking splits, or loading model checkpoints onto the GPU.

This phase adds a read-only data-contract audit. It is deliberately not a
training command and does not claim that encoder checkpoints or tokenizer
assets are ready.

## Important integration finding

The current sequence preparation scripts emit legacy JSONL rows:

- DNA: \`chromosome\`, \`start\`, \`end\`, \`sequence\`, quality fractions, and
  split; no canonical \`record_id\`, \`modality\`, \`entity\`, or
  \`sequence_metadata\` object.
- RNA: transcript/gene identifiers and sequence metadata in a flat row.
- Protein: protein/gene identifiers and sequence in a flat row.
- Text: \`prepare_corpus.py\` currently emits plain text corpus files, not
  \`BioTextRecord\` JSONL.

By contrast, \`AlignmentPairDataset\` consumes unified \`SequenceRecord\` /
\`BioTextRecord\` JSONL and an alignment JSONL that references exact record IDs.
The existing \`LegacyJSONLSequenceSource\` can read sequence legacy formats,
but it does not itself write canonical JSONL. Therefore, do not point the
pretraining orchestrator directly at the current legacy preparation outputs.

The alignment metadata must also come from explicit graph/entity bindings with
evidence. Do not infer gene/transcript/protein identity from similar names,
sequence content, or row order.

## Read-only audit

Run from the repository root after preparing the alignment JSONL and the four
canonical record JSONL files:

\`\`\`powershell
python -m compileall .\\scripts\\audit_multimodal_pretraining_readiness.py .\\tests\\test_multimodal_pretraining_readiness.py
python -m unittest discover -s tests -p "test_multimodal_pretraining_readiness.py" -v

python .\\scripts\\audit_multimodal_pretraining_readiness.py \`
  --alignment-jsonl .\\data\\alignment\\alignment_pairs.jsonl \`
  --dna-records .\\data\\records\\dna.jsonl \`
  --rna-records .\\data\\records\\rna.jsonl \`
  --protein-records .\\data\\records\\protein.jsonl \`
  --text-records .\\data\\records\\text.jsonl \`
  --report .\\data\\reports\\multimodal_pretraining_readiness.json \`
  --strict
\`\`\`

The command only reads input files and writes the requested JSON report.
With \`--strict\`, it exits with code 2 if the data contract is blocked.
A successful data-contract result is still labelled
\`data_contract_passed_model_checks_pending\`.

## Checks performed

- JSONL syntax and alignment example IDs.
- Train/validation/test split counts and required train + validation presence.
- Explicit alignment coverage for all four modalities (DNA, RNA, Protein, Text); missing any modality blocks readiness and is listed in the report.
- Cross-modal pair structure, relation metadata, and non-empty evidence.
- Unique referenced record IDs, record availability, modality and schema.
- Sequence alphabet and declared sequence length.
- Record split consistency with alignment split.
- Legacy rows without canonical record IDs are surfaced rather than silently
  treated as valid records.

## Checks intentionally not performed

- Loading encoder checkpoints or tokenizer model files.
- Verifying vocabulary sizes against checkpoint embedding matrices.
- Verifying pooled hidden dimensions against \`input_dims\`.
- Biological correctness of entity reconciliation or evidence.
- GPU memory, throughput, or model quality.

DNA/RNA tokenizer vocabularies currently use 4^6 + 5 = 4101 IDs; the protein
tokenizer uses 31 IDs. The text tokenizer is project/checkpoint-specific.
These expected sizes are informational only: actual checkpoint compatibility
must be checked in a later model-loading smoke test.

## 8 GB VRAM preparation

Keep the first real-data test separate from full training. Start with a tiny
number of referenced pairs, CPU FP32, and short modality-specific lengths.
Only after data and tokenizer/checkpoint compatibility pass should a CUDA
smoke test be attempted. Gradient accumulation does not reduce activation
memory for an individual micro-batch. The Phase 3.7.2 conservative defaults
(batch size 2, accumulation 8, max length 512) are starting points, not
measured RTX 5060 Laptop performance guarantees.
