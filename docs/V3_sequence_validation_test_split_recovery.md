# V3 RNA / Protein validation and test split recovery

This utility reconstructs only RNA or protein validation/test JSONL files from the original NCBI FASTA. It does not generate a train file. Default output locations are separate full-data directories, preserving the existing smoke-test files.

## Source-compatible behavior
- Reuses existing FASTA parsers, sequence normalizers, and stable split functions from scripts/prepare_rna.py and scripts/prepare_protein.py.
- Split policy remains SHA-256 of seed plus entity accession, with 80/10/10 train/validation/test thresholds.
- RNA defaults: chunk size 4096, stride 2048, minimum valid fraction 0.95, seed 42.
- Protein defaults: chunk size 1024, stride 1024, minimum length 1, seed 42.
- Tail chunks are retained as in the original preparation scripts.

## PowerShell workflow
Run dry-run first. It scans the FASTA, validates the optional MD5, and reports entity/window counts without writing JSONL output files.

### RNA dry-run
    python .\scripts\recover_sequence_splits.py `
      --modality rna `
      --input "E:\genomeGPT\genomeData\GRCh38_rna\ncbi_dataset\data\GCF_000001405.40\rna.fna" `
      --expected-md5 262389ab4efbd7a5fffaebf67822b76b `
      --dry-run

Expected counts for seed 42: validation 18,775 entities / 45,241 windows; test 18,731 entities / 45,101 windows.

Then run the same command without --dry-run to write data/processed/rna/full/.

### Protein dry-run
    python .\scripts\recover_sequence_splits.py `
      --modality protein `
      --input "E:\genomeGPT\genomeData\GRCh38_protein\ncbi_dataset\data\GCF_000001405.40\protein.faa" `
      --expected-md5 613c39defcac11f8497431dea56b5ec8 `
      --dry-run

Expected counts for seed 42: validation 13,684 entities / 16,854 windows; test 13,832 entities / 17,090 windows.

Then run the same command without --dry-run to write data/processed/protein/full/.

## Audit and overwrite policy
Each recovery writes validation.jsonl, test.jsonl, and recovery_audit.json. The audit records source size/MD5, parameters, entity/window counts, output sizes, and SHA-256 digests. Existing output files are refused by default. The --overwrite option is explicit opt-in.

Run tests:
    python -m unittest tests.test_recover_sequence_splits -v
    python -m compileall -q .\scripts\recover_sequence_splits.py .\tests\test_recover_sequence_splits.py

Recovered full splits are not yet connected to the unified conversion pipeline. After local recovery is validated, review converter input paths and rebuild unified RNA/protein data in a separate staging directory. Do not replace current unified data until counts and cross-split duplicate audit are reviewed.