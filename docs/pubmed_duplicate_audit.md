# PubMed Duplicate PMID Audit, Classification, and Quarantine

## Purpose

Classify repeated PubMed identifiers before canonical multimodal conversion. The source is read-only. The tool does not repair text or claim that the first occurrence is authoritative.

## Classification policy

- Single PMID occurrence: retain it.
- Exact full-record copies: retain one source occurrence and count removed copies.
- Metadata-only variants: when exact title and abstract strings agree and populated DOI values do not disagree, retain the first source occurrence as a deterministic conversion candidate. Preserve every full-record variant, source line, hash, and candidate flag in a separate metadata-variants JSONL. The first occurrence is not asserted to be scientifically authoritative.
- Content conflicts: if title or abstract differs, quarantine every record for that PMID. No text version is selected.
- DOI conflicts: if a PMID has more than one distinct non-empty DOI, quarantine every record, even when title and abstract match.
- Missing PMID: retain every record independently; do not infer an ID.

DOI comparison is case-insensitive after trimming whitespace. Empty DOI values do not conflict with a single populated DOI. Title and abstract comparisons are exact string comparisons; no normalization or mojibake repair is attempted.

## Outputs

- Retained candidate JSONL (`--output`).
- Full-record quarantine JSONL (`--quarantine-output`).
- Metadata-only variants JSONL (`--metadata-output`; default is derived from the retained output name).
- Audit JSON (`--audit-output`) with source SHA-256, counts, source lines, hashes, conflict categories, and explicit policy.

The metadata-variants file is an audit artifact. It is not an instruction to merge bibliographic metadata into the retained candidate.

## Run

```powershell
python -m compileall .\scripts\audit_pubmed_duplicates.py .\tests\test_pubmed_duplicate_audit.py
python -m unittest tests.test_pubmed_duplicate_audit -v

python -m scripts.audit_pubmed_duplicates `
  --input .\data\processed\normalized\pubmed-261207.utf8.jsonl `
  --output .\data\processed\normalized\pubmed-261207.deduplicated.v2.jsonl `
  --quarantine-output .\data\processed\normalized\pubmed-261207.conflicts.v2.jsonl `
  --metadata-output .\data\processed\normalized\pubmed-261207.metadata_variants.v2.jsonl `
  --audit-output .\data\processed\normalized\pubmed-261207.duplicate_audit.v2.json
```

Review all outputs before using retained candidates for training. PASS means the audit completed, not that every retained record is authoritative or free of encoding damage. The original source remains unchanged.
