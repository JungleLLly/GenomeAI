# PubMed JSONL Encoding Normalization

## Purpose

\`scripts/normalize_pubmed_encoding.py\` converts a PubMed JSONL file containing valid UTF-8 mixed with isolated non-UTF-8 bytes into strict UTF-8 JSONL. It never modifies the source file and writes a JSON audit containing one event per repaired byte.

This is a byte-preserving normalization policy, not a claim that the source's original encoding is known with certainty.

## Normalization policy

1. Decode each input line as UTF-8 with \`surrogateescape\`, preserving undecodable bytes for explicit handling.
2. Preserve all valid UTF-8 characters unchanged.
3. Map invalid bytes through CP1252 when that byte has a defined CP1252 mapping.
4. For CP1252-undefined bytes (notably \`0x81\`, \`0x8D\`, and \`0x90\`), preserve the numeric byte value as the corresponding Unicode C1 control code point. The audit records this separately. This retains byte identity but does not recover the intended glyph.
5. Require each line to be a JSON object containing \`pmid\`, \`title\`, and \`abstract\`.
6. Reject malformed JSON, duplicate JSON object keys, normalized key collisions, non-finite JSON numbers, and any value that cannot be serialized as strict UTF-8.
7. Write output and audit to temporary files first. The original source is read-only.

The default mode allows C1 preservation and reports it. Use \`--strict-undefined\` to abort without committing either output if any CP1252-undefined bytes are found.

## Windows PowerShell usage

From the repository root:

\`\`\`powershell
python -m scripts.normalize_pubmed_encoding \`
  --input .\\data\\raw\\ncbi\\pubmed-261207.jsonl \`
  --output .\\data\\processed\\normalized\\pubmed-261207.utf8.jsonl \`
  --audit-output .\\data\\processed\\normalized\\pubmed-261207.encoding_audit.json
\`\`\`

The output directory is created when necessary. Existing output or audit files are not overwritten unless \`--overwrite\` is supplied.

For a strict run that rejects undefined CP1252 bytes:

\`\`\`powershell
python -m scripts.normalize_pubmed_encoding \`
  --input .\\data\\raw\\ncbi\\pubmed-261207.jsonl \`
  --output .\\data\\processed\\normalized\\pubmed-261207.utf8.jsonl \`
  --audit-output .\\data\\processed\\normalized\\pubmed-261207.encoding_audit.json \`
  --strict-undefined
\`\`\`

## Audit contents

The audit JSON includes:

- source and output paths;
- SHA-256 hashes of the exact source and normalized output bytes;
- total and normalized record counts;
- number of records containing repairs;
- total repair-event count;
- per-action and per-undefined-byte counters;
- one event per invalid byte, including line number, PMID, JSON path, character offset within the JSON string, original byte in hexadecimal, action, replacement, and replacement code point.

The string offset is a character offset in the decoded JSON string, not a byte offset in the original file.

## Validation after normalization

First run the focused tests:

\`\`\`powershell
python -m unittest tests.test_pubmed_encoding_normalizer -v
\`\`\`

Then run the normalizer and verify the output is strict UTF-8 JSONL:

\`\`\`powershell
@'
import json
from pathlib import Path

path = Path(r"data/processed/normalized/pubmed-261207.utf8.jsonl")
count = 0
with path.open("r", encoding="utf-8", errors="strict") as handle:
    for line_number, line in enumerate(handle, start=1):
        record = json.loads(line)
        assert isinstance(record, dict), line_number
        assert all(key in record for key in ("pmid", "title", "abstract")), line_number
        count += 1

print("Validated records:", count)
'@ | python -
\`\`\`

Compare this count with \`total_records\` in the audit. The audit's C1 counts should also be reviewed before using the normalized text in downstream training or alignment.

## Important limitation

UTF-8 validity and JSON validity do not detect mojibake that is already represented by valid Unicode characters (for example, garbled text created by an earlier incorrect decoding). This tool does not attempt heuristic language repair or semantic reconstruction. Such cases require separate quality review or re-fetching the source record from an authoritative source.
