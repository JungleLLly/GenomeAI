# RNA/Protein Cross-Split Training Data Filter

This tool creates filtered copies of RNA and Protein Train/Validation/Test JSONL.
It never edits source JSONL files and does not rebuild Unified Dataset.

## Filtering policy

- Reconstruct complete entities from coordinate-ordered windows before comparing hashes.
- RNA overlapping windows are joined only when their overlapping sequence agrees. Fully-contained trailing windows emitted by `prepare_rna.py` are accepted when they exactly match the already reconstructed sequence; conflicting contained windows invalidate the entity.
- Protein non-overlapping windows are joined at exact coordinate boundaries.
- A malformed window, invalid alphabet, split mismatch, stable-split mismatch, invalid coordinates,
  sequence-hash mismatch, inconsistent gene metadata, or window gap excludes the entire entity.
- Exact complete-sequence duplicates are retained once, with priority Train > Validation > Test.
- Within one split, the first entity in source order wins.
- This is exact full-sequence deduplication, not substring matching or homology detection.
- Original records are not deleted; excluded records remain in the source files.

## Run on Windows PowerShell

    python -m compileall -q .\scripts\filter_cross_split_training_data.py .\tests\test_filter_cross_split_training_data.py
    python -m unittest tests.test_filter_cross_split_training_data -v

    python .\scripts\filter_cross_split_training_data.py --modality rna --output-dir .\data\processed\rna\filtered_v1 --report .\reports\rna_training_filter_v1.json

    python .\scripts\filter_cross_split_training_data.py --modality protein --output-dir .\data\processed\protein\filtered_v1 --report .\reports\protein_training_filter_v1.json

The output directories must not already contain Train/Validation/Test files unless
--overwrite is explicitly supplied. Keep filtered outputs separate from source data.
Review the JSON reports before using these files downstream.

A PASS report means the three input files were present and the filter found no malformed
rows, invalid windows, blank lines, or non-contiguous entity records. REVIEW means the
report contains data-quality issues requiring inspection; do not rebuild Unified Dataset
from that output until the issue is understood.

## Expected output

Each modality receives train.jsonl, validation.jsonl, and test.jsonl in its own
filtered output directory. Reports include input/output file hashes, rows and entities
before/after filtering, exclusion reasons, and bounded diagnostic samples.
