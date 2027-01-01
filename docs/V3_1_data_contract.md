# GenomeAI unified data contract (Phase 1)

## Purpose

This phase adds a normalized data contract and adapters without rewriting or
renaming existing V1/V2 scripts, datasets, model classes, checkpoints, or
processed JSONL files. Existing training entry points remain the source of
truth until later migration phases.

## Modules

- genome_data.schema: immutable typed records for DNA, RNA, protein, and biomedical text.
- genome_data.adapters: read-only adapters for existing DNA/RNA/protein JSONL.
- genome_data.interfaces: structural protocols and a model-batch-preserving
  adapter for existing PyTorch MLM datasets.

## SequenceRecord

Every sequence record has a stable record ID, modality, entity reference,
sequence, sequence metadata, optional split, optional reference assembly,
optional coordinates, provenance, and modality-specific attributes.

Coordinates use an explicit coordinate system. Legacy preparation scripts
currently emit zero-based, end-exclusive offsets; the adapter records that
convention rather than silently converting values.

The sequence metadata length is checked against the actual sequence. If
coordinates are present, the coordinate span must equal the sequence length.
The adapter computes SHA-256 when a legacy row does not provide it.

Legacy RNA and protein quality metrics may describe the whole source molecule
rather than an individual chunk. The adapter therefore marks legacy statistics
with statistics_scope=legacy-unspecified unless the source row states a scope.
Do not treat these fields as chunk-level measurements without recalculation.

## Model-facing dataset interface

Existing MLM models expect input_ids, labels, and attention_mask.
SequenceDatasetAdapter exposes the modality as a dataset property while
leaving each returned batch mapping unchanged. This avoids adding unexpected
keys to existing training loops.

## Backward compatibility

- No existing V1/V2 source file is modified by this phase.
- No existing JSONL file is rewritten.
- No existing checkpoint is migrated or modified.
- DNA/RNA/Protein tokenizers remain separate; equal token IDs across
  modalities do not imply equal biological meaning.
- BioTextGPT remains on its existing text corpus and tokenizer path.
- BioTextRecord provides a typed document contract for future text ingestion.

## Tests

Run from the repository root:

    python -m unittest tests.test_unified_data_interface -v

The test suite checks record round-tripping, validation, legacy JSONL
normalization, and preservation of the existing MLM batch contract.
