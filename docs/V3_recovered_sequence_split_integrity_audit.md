# Recovered RNA/Protein Split Integrity Audit

This audit is read-only with respect to dataset JSONL inputs. It streams Train, Validation,
and Test files, computes file and sequence SHA-256 digests, checks record structure,
coordinates, alphabets, stable entity assignment, duplicate entity-window records, and
entity leakage across splits.

Identical sequence hashes associated with distinct entity identifiers across splits are
reported for investigation; they are not automatically classified as entity leakage.

## Defaults

- RNA: \`data/processed/rna/train.jsonl\`, \`data/processed/rna/full/validation.jsonl\`,
  \`data/processed/rna/full/test.jsonl\`; entity key \`transcript_id\`.
- Protein: \`data/processed/protein/train.jsonl\`, \`data/processed/protein/full/validation.jsonl\`,
  \`data/processed/protein/full/test.jsonl\`; entity key \`protein_id\`.
- Seed: 42. Split assignment must match the SHA-256 policy in
  \`scripts/prepare_rna.py\` and \`scripts/prepare_protein.py\`.

## Run tests

\`\`\`powershell
python -m compileall -q .\\scripts\\audit_recovered_sequence_splits.py .\\tests\\test_audit_recovered_sequence_splits.py
python -m unittest tests.test_audit_recovered_sequence_splits -v
\`\`\`

## Run full data audits

Run from the repository root:

\`\`\`powershell
python .\\scripts\\audit_recovered_sequence_splits.py --modality rna --report .\\reports\\rna_split_integrity.json
python .\\scripts\\audit_recovered_sequence_splits.py --modality protein --report .\\reports\\protein_split_integrity.json
\`\`\`

The report files are optional outputs and are written only when \`--report\` is supplied.
They should be stored outside the source dataset directories. A failing audit exits with
status 1; a passing audit exits with status 0.

## Interpretation and limits

- Any malformed record, missing required field, invalid sequence symbol, incorrect
  coordinate/length, sequence SHA mismatch, wrong split label, stable split mismatch,
  duplicate entity-window, missing file, or cross-split entity intersection fails.
- Shared sequence hashes across distinct accessions are reported, not failed automatically.
  Biological sequences may be identical for different accessions.
- This audit validates the current Train bytes but cannot prove they are unchanged from a
  historical pre-recovery baseline without an independently recorded baseline checksum.
- It does not alter source JSONL files, recovery manifests, or Unified Dataset artifacts.
- Do not rebuild Unified Dataset until both RNA and Protein audits pass and the reports
  have been reviewed.
