# PubMed Duplicate PMID Audit and Quarantine

## Purpose

Audit duplicate PubMed identifiers in normalized UTF-8 JSONL before canonical
multimodal conversion. The tool does not mutate its source and does not infer
which conflicting version is scientifically correct.

## Policy

- Exact duplicate JSON records with the same PMID: retain the first occurrence
  and count the additional copies.
- Same PMID with non-identical JSON records: quarantine every occurrence in
  that PMID group. No version is selected.
- Missing PMID: retain each record independently; no identifier is inferred.
- Every quarantined row includes source line, PMID, canonical-record SHA-256,
  reason, and the complete original parsed record.
- The audit report records source SHA-256, counts, conflicting PMIDs, source
  lines, and per-record hashes.

This is deliberately conservative. Even if only an abstract differs, this
utility does not repair text or decide which abstract is authoritative.

## Run

```powershell
python -m compileall .\scripts\audit_pubmed_duplicates.py .\tests\test_pubmed_duplicate_audit.py
python -m unittest tests.test_pubmed_duplicate_audit -v

python -m scripts.audit_pubmed_duplicates `
  --input .\data\processed\normalized\pubmed-261207.utf8.jsonl `
  --output .\data\processed\normalized\pubmed-261207.deduplicated.jsonl `
  --quarantine-output .\data\processed\normalized\pubmed-261207.duplicate_quarantine.jsonl `
  --audit-output .\data\processed\normalized\pubmed-261207.duplicate_audit.json
```

Review the audit and quarantine before using the retained file as the text
input to multimodal conversion. The quarantine is an evidence-preserving
holding area, not a deletion. Resolve conflicts against an authoritative
PubMed source in a separate, explicit curation step if they must be restored.
