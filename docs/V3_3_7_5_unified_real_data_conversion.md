# V3 Phase 3.7.5 — Unified Real-Data Conversion Pipeline

## Goal

Convert existing modality-specific source JSONL into the canonical
`SequenceRecord` and `BioTextRecord` contracts without modifying source
files or inventing cross-modal biological identity.

## Outputs

The CLI writes one canonical JSONL per supplied modality:

- `dna.jsonl`, `rna.jsonl`, and `protein.jsonl`: canonical
  `SequenceRecord` objects, preserving source identifiers, sequence
  coordinates, split labels, sequence statistics, source path, and provenance.
- `text.jsonl`: canonical `BioTextRecord` objects from PubMed JSONL,
  preserving PMID, title, abstract, DOI and other supported source attributes.
- `conversion_report.json`: input counts, output paths, split counts,
  duplicate handling, exact-content duplication, parent-entity split
  conflicts, and DNA coordinate-overlap findings.

Existing canonical sequence rows are read as `SequenceRecord`; legacy rows
are normalized through `LegacyJSONLSequenceSource`. PubMed documents are
assigned stable record IDs from PMID (or a content digest when PMID is absent).
Existing sequence split labels are preserved. Missing sequence split labels
use deterministic SHA-256 80/10/10 assignment.

## Safety and identity rules

- Input files are read-only; outputs are written to a separate directory.
- Conflicting duplicate record IDs fail closed. Identical duplicates are
  deduplicated and counted.
- The audit reports cross-split duplicate sequence/text content, RNA/protein
  parent-entity split conflicts, and cross-split overlapping DNA coordinates.
- DNA may have multiple genomic regions in different splits; the audit checks
  actual coordinate overlap rather than treating a chromosome as one split.
- This step does not infer gene/transcript/protein identity from names,
  sequence similarity, or row order.
- Graph entity bindings and evidence-backed alignment pairs remain a separate,
  explicitly curated input to the existing graph-alignment builder.

## Run

From the repository root, pass the existing prepared JSONL files. Multiple
split files can be supplied after each input option:

```powershell
python -m compileall .\genome_data\conversion.py .\scripts\convert_multimodal_records.py .\tests\test_multimodal_record_conversion.py
python -m unittest discover -s tests -p "test_multimodal_record_conversion.py" -v

python .\scripts\convert_multimodal_records.py `
  --dna-input .\data\processed\dna\train.jsonl .\data\processed\dna\validation.jsonl .\data\processed\dna\test.jsonl `
  --rna-input .\data\processed\rna\train.jsonl .\data\processed\rna\validation.jsonl .\data\processed\rna\test.jsonl `
  --protein-input .\data\processed\protein\train.jsonl .\data\processed\protein\validation.jsonl .\data\processed\protein\test.jsonl `
  --text-input E:\genomeGPT\genomeData\pubmed\pubmed.jsonl `
  --output-dir .\data\processed\unified `
  --sequence-source NCBI
```

Replace the PubMed input path with the actual parsed PubMed JSONL path on the
machine. Do not pass the plain-text corpus used for language-model training;
this converter expects source PubMed JSONL with PMID/title/abstract fields.

The report is a review artifact, not a claim that the full pretraining
contract has passed. Run the Phase 3.7.4 readiness audit after explicit graph
bindings and alignment examples have been generated. Successful conversion
does not establish encoder/tokenizer readiness or authorize GPU training.
