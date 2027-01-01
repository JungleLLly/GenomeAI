# V3 Phase 3.7.7 — Real-Data Alignment Readiness & Dataset Quality Audit

## Goal

Audit the materialized positive alignment JSONL against the canonical four-modality records, explicit record-to-entity bindings, and evidence-backed graph. The command is read-only with respect to all inputs and writes a machine-readable report.

## Run

Run after Phase 3.7.6 materialization:

```powershell
python -m compileall .\genome_knowledge\alignment_readiness.py .\scripts\audit_real_data_alignment_readiness.py .\tests\test_alignment_readiness.py
python -m unittest tests.test_alignment_readiness -v

python .\scripts\audit_real_data_alignment_readiness.py `
  --alignment .\data\processed\unified\alignment.jsonl `
  --graph .\data\knowledge_graph\combined_graph.json `
  --bindings .\data\processed\unified\entity_bindings.jsonl `
  --dna-records .\data\processed\unified\dna.jsonl `
  --rna-records .\data\processed\unified\rna.jsonl `
  --protein-records .\data\processed\unified\protein.jsonl `
  --text-records .\data\processed\unified\text.jsonl `
  --report .\data\processed\unified\alignment_readiness_report.json `
  --batch-size 8
```

Use `--strict` to return exit code 2 when blockers exist. A nonzero blocker count is an audit result, not a parser/runtime failure.

## Checks

- Every alignment example has a unique ID, supported directed cross-modal endpoints, and a valid split.
- Both endpoint records exist in the declared canonical modality and have the same split as the example.
- Endpoint entity IDs match explicit bindings; the directed entity relation exists in the graph.
- Evidence references exactly match the referenced graph relation.
- Duplicate directed relation/record pairs and records appearing across alignment splits are rejected.
- Per-modality record, bound/unbound, split, and alignment participation counts.
- Directed modality-pair group counts per split. Each group needs at least two training examples to form an InfoNCE batch; `--batch-size` is reported as a batching target, not a throughput promise.
- Missing train, validation, or test coverage is reported.

## Interpretation and limits

`structurally_ready_for_contrastive_smoke_test` means only that no structural blocker was found by these checks. It does not prove biological correctness of graph assertions or upstream bindings, balanced sampling, tokenizer/checkpoint compatibility, GPU memory feasibility, or model quality. The report explicitly records these unchecked dimensions.

The audit does not mutate, repair, normalize, or infer identities in source files. Missing explicit bindings are reported as unbound records; no binding is fabricated.
