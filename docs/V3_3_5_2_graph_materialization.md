# V3 Phase 3.5.2 — Review-approved Graph Materialization

## Purpose

Materialize only human-approved cross-database entity groups from the Phase
3.5.1 integration plan. This is a new output graph; source snapshots are never
mutated.

## Decision file

Every candidate group in a freshly recomputed integration plan must be
explicitly approved or rejected. An approved entry must repeat the exact
candidate group ID and member IDs, and choose a canonical ID from those
members. Metadata differences require explicit overrides.

Example:

```json
{
  "schema_version": "1.0",
  "approved_groups": [
    {
      "group_id": "candidate:gene:Ensembl:ENSG00000141510|gene:NCBI:7157",
      "member_entity_ids": [
        "gene:Ensembl:ENSG00000141510",
        "gene:NCBI:7157"
      ],
      "canonical_entity_id": "gene:NCBI:7157",
      "metadata_overrides": {}
    }
  ],
  "rejected_group_ids": []
}
```

If the plan reports `preferred_name`, `synonyms`, or `attributes` differences,
the decision must include an explicit override for each differing field.
For `attributes`, the override is the complete selected attributes object.

## PowerShell

```powershell
python scripts/materialize_knowledge_graph.py `
  --input "data\knowledge_graph\combined_human.json" `
  --decisions "data\knowledge_graph\review_decisions.json" `
  --output "data\knowledge_graph\materialized_human.json" `
  --audit-output "data\knowledge_graph\materialization_audit.json"
```

The graph and audit manifest are written separately. The audit records
source-to-canonical mappings, original member entity records, remapped
relation IDs, rejected groups, and relations suppressed because their
endpoints became the same canonical entity. Evidence references are retained
on all materialized relations.

## Safety rules

- No implicit approvals or automatic entity merges.
- Canonical IDs must be selected from the approved source members.
- Exact source identifiers are unioned without rewriting their values.
- Metadata conflicts require explicit reviewer overrides.
- Relations retain their evidence; remapped relations retain their source ID
  in qualifiers and in the audit manifest.
- Self-relations created by an approved merge are omitted from the graph but
  fully recorded in the audit manifest.
- The input graph is not mutated.
