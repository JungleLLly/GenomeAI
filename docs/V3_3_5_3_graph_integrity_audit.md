# V3 Phase 3.5.3 — Knowledge Graph Integrity Audit

## Purpose

Provide a deterministic, read-only validation pass for the evidence-first
knowledge graph and the Phase 3.5.2 materialization audit manifest. This
phase checks structural invariants and audit consistency; it does not repair
data, infer biological relationships, or merge entities.

## Checks

- Entity dictionary keys match entity IDs; entity types and external
  identifiers are valid and unique within each entity.
- Relation dictionary keys match relation IDs; relation endpoints exist,
  endpoint types match the relation contract, self-relations are absent, and
  every relation has traceable evidence.
- Optional materialization audit schema, source-to-canonical mappings,
  approved/rejected group decisions, canonical entity presence, remapped
  relation references, suppressed relation evidence, and entity/relation
  counts are consistent.
- Findings are deterministic and include stable codes, severity, and item IDs.

## PowerShell

Validate a graph snapshot:

```powershell
python scripts/validate_knowledge_graph.py `
  --input "data\\knowledge_graph\\materialized_human.json" `
  --report-output "data\\knowledge_graph\\integrity_report.json"
```

Validate both graph and materialization audit:

```powershell
python scripts/validate_knowledge_graph.py `
  --input "data\\knowledge_graph\\materialized_human.json" `
  --audit "data\\knowledge_graph\\materialization_audit.json" `
  --report-output "data\\knowledge_graph\\integrity_report.json"
```

Exit code is 0 when no errors are found and 1 when integrity errors are
reported. Warnings are reserved for non-fatal conditions. The report is
written to stdout and, when requested, to the report-output path.

## Scope and limitations

This validator checks internal graph consistency and materialization audit
bookkeeping. It does not verify that external source records still exist,
that source databases have not revised their content, or that biological
claims are scientifically correct. Those require source-specific refresh and
domain review.
