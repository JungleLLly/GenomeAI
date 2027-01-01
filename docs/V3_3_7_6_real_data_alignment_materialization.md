# V3 Phase 3.7.6 — Real-Data Alignment Materialization & Validation

## Goal

Join canonical DNA/RNA/Protein/Text records to evidence-backed knowledge-graph relations using an explicit, audited binding file. Emit deterministic alignment examples accepted by the existing `AlignmentPairDataset`.

## Inputs

- Knowledge graph JSON produced by the existing graph pipeline.
- Four canonical JSONL files produced by Phase 3.7.5. Every record must have an explicit `train`, `validation`, or `test` split.
- A curated JSONL binding file. Each line has exactly the required identity fields:
  `{"record_id":"ENST000...","modality":"rna","entity_id":"ensembl:transcript:ENST000..." }`
  An optional `split` may be included; if present it must agree with the canonical record.

Bindings are assertions supplied by an upstream mapping process. This command does not derive bindings from names, sequence similarity, or row order.

## Run

```powershell
python .\scripts\materialize_real_data_alignment.py `
  --graph .\data\knowledge_graph\combined_graph.json `
  --bindings .\data\processed\unified\entity_bindings.jsonl `
  --dna-records .\data\processed\unified\dna.jsonl `
  --rna-records .\data\processed\unified\rna.jsonl `
  --protein-records .\data\processed\unified\protein.jsonl `
  --text-records .\data\processed\unified\text.jsonl `
  --output .\data\processed\unified\alignment.jsonl `
  --audit-output .\data\processed\unified\alignment_audit.json
```

## Validation guarantees

- Every binding resolves to an existing graph entity and a record in the declared modality.
- Duplicate identical bindings are idempotent; conflicting/missing references fail closed.
- Graph relation direction, relation ID/type, qualifiers, and traceable evidence are retained.
- Pair generation excludes cross-split endpoints. The audit counts excluded candidate combinations.
- Output examples have deterministic IDs and split assignments and match the existing alignment JSONL contract.
- Per-modality record/binding/pair coverage and split counts are reported.
- The command writes new outputs and does not modify graph, binding, or record inputs.

A successful run validates the materialized positive-pair dataset only. It does not claim balanced modality coverage, produce negative pairs, prove the scientific correctness of upstream bindings, or authorize model training.
