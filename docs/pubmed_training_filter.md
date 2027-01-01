# PubMed Training Data Filter

## Purpose

Create a conservative training-only PubMed JSONL from the normalized UTF-8 source. This is filtering, not encoding repair or scientific curation. The normalized source and duplicate-audit artifacts remain unchanged.

## Policy

- Exclude every source record listed in the duplicate audit's \`conflicts\` groups (content or DOI conflicts).
- For metadata-only variants and exact duplicate PMIDs, keep the first eligible source occurrence as a deterministic candidate. This does not make it authoritative.
- Exclude records with missing/blank PMID.
- Exclude a record if any string field contains a C1 control code point (U+0080–U+009F) or the replacement character U+FFFD.
- Preserve all other Unicode as-is, including Greek letters, chemical subscripts, and mathematical symbols. No mojibake heuristics or rewriting are performed.
- Verify the source SHA-256 against the duplicate audit and verify every conflict row's PMID and canonical record hash before excluding it.

The filter reports counts by exclusion reason and source/audit/output SHA-256 values. PASS means filtering and integrity checks completed; it does not guarantee every retained abstract is semantically perfect.

## Run (Windows PowerShell)

\`\`\`powershell
python -m compileall .\\scripts\\prepare_pubmed_training_data.py .\\tests\\test_pubmed_training_filter.py
python -m unittest tests.test_pubmed_training_filter -v

python -m scripts.prepare_pubmed_training_data \`
  --input .\\data\\processed\\normalized\\pubmed-261207.utf8.jsonl \`
  --duplicate-audit .\\data\\processed\\normalized\\pubmed-261207.duplicate_audit.v2.json \`
  --output .\\data\\processed\\training\\pubmed-261207.train_ready.jsonl \`
  --audit-output .\\data\\processed\\training\\pubmed-261207.train_ready_audit.json
\`\`\`

Output paths must not already exist. Choose new output names rather than silently overwriting prior training artifacts.
