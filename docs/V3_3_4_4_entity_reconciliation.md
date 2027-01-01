# V3 Phase 3.4.4 — Cross-Database Entity Reconciliation

## Purpose

This phase audits exact cross-database identifier overlaps across imported
knowledge graph snapshots. It produces candidate entity pairs and explicit
identifier conflicts. It does **not** merge entities, rewrite identifiers,
create biological assertions, or match by symbol/name/synonym.

## Matching policy

- Index identifiers by the exact `(namespace, value)` pair.
- A shared identifier on exactly two entities of the same entity type yields
  a candidate pair.
- An identifier shared by more than two entities is an ambiguity conflict.
- An identifier shared across different entity types is a type conflict.
- Names and synonyms are never used as matching keys.
- Adjacent relation evidence is included as provenance context only; it is
  not misrepresented as direct evidence for the identifier equivalence.
- Every candidate remains unmerged and requires downstream review.

This supports the current NCBI Gene ↔ Ensembl Gene bridge because the NCBI
gene2ensembl importer and Ensembl BioMart importer both retain the
`NCBI Gene` namespace. It does not invent an Ensembl ↔ UniProt mapping when
the source snapshots contain no shared identifier.

## Inputs and output

Input files are graph JSON files created by the NCBI, Ensembl, and Reactome
ingestion scripts. Repeat `--input` to combine multiple snapshots. Graphs
with conflicting entity or relation IDs are rejected instead of silently
overwriting data.

The JSON report includes entity and identifier counts, candidate pairs,
shared identifiers, adjacent evidence context, ambiguous identifier
conflicts, unmatched entities, and the explicit no-auto-merge policy.

## PowerShell example

```powershell
$Out = "data\knowledge_graph\reconciliation"
New-Item -ItemType Directory -Force -Path $Out | Out-Null

python scripts/reconcile_knowledge_graph.py `
  --input "data\knowledge_graph\ncbi_human.json" `
  --input "data\knowledge_graph\ensembl_human.json" `
  --input "data\knowledge_graph\reactome_human.json" `
  --output "$Out\entity_reconciliation_report.json"
```

Use graph JSON snapshots generated from the same intended organism and
compatible source releases. The CLI does not infer species compatibility
from entity names; verify source reports before combining them.

## Validation

Tests use synthetic graphs to verify exact-ID matching, name-match exclusion,
ambiguous and cross-type conflict handling, evidence context, JSON output,
and graph immutability.

```powershell
python -m compileall .\genome_knowledge .\scripts\reconcile_knowledge_graph.py .\tests\test_entity_reconciliation.py
python -m unittest discover -s tests -p "test_entity_reconciliation.py" -v
python -m unittest discover -s tests -p "test_biological_knowledge_graph.py" -v
python -m unittest discover -s tests -v
```
