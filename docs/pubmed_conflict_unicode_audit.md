# PubMed Conflict Unicode Audit

## Purpose

This read-only tool analyzes PMID groups already quarantined by the duplicate audit. It diagnoses character differences; it does not repair text, choose an authoritative record, or modify source data.

## Integrity checks

- The normalized UTF-8 JSONL source SHA-256 must match the duplicate audit.
- Every referenced physical source line is read and its canonical JSON SHA-256 checked.
- Every source record PMID must match its conflict group.
- Missing, blank, invalid, or mismatched source records are rejected.

## Analysis

Title and abstract are analyzed independently. Each distinct variant pair reports SequenceMatcher similarity, changed spans, escaped text and context, Unicode codepoints, names, and categories. The report also aggregates changed-codepoint frequencies.

Heuristic classifications distinguish NFC normalization, whitespace, punctuation/whitespace, configured suspicious codepoints, and other differences. The default suspicious set includes U+FFFD and C1 controls U+0080-U+009F. Additional codepoints can be supplied repeatedly. These are review signals, not proof of corruption. Non-ASCII text is not inherently erroneous.

## Windows PowerShell

The commands and arguments below are ASCII-only, avoiding non-ASCII Python source passed through the PowerShell pipeline.

```powershell
python -m compileall .\scripts\audit_pubmed_conflict_unicode.py .\tests\test_pubmed_conflict_unicode_audit.py
python -m unittest tests.test_pubmed_conflict_unicode_audit -v

python -m scripts.audit_pubmed_conflict_unicode `
  --input .\data\processed\normalized\pubmed-261207.utf8.jsonl `
  --audit .\data\processed\normalized\pubmed-261207.duplicate_audit.v2.json `
  --output .\data\processed\normalized\pubmed-261207.conflict_unicode_audit.v1.json `
  --suspicious-codepoint 7AC4 `
  --suspicious-codepoint 201A
```

U+7AC4 and U+201A are included because they were observed in PMID 43241407. Add further codepoints only after inspecting actual Unicode evidence.

## Output and limitations

The JSON report includes source hashes, group and field classifications, pairwise differences, escaped variants, Unicode metadata, and changed-codepoint frequencies.

PASS means the report was generated after integrity checks. It does not mean every conflict is an encoding error or that any replacement is scientifically correct. SequenceMatcher is an alignment heuristic, not a semantic equivalence test. Inputs remain unchanged.
