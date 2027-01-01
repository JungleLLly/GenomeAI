# V3 Phase 3.5.6 — Knowledge Graph Query CLI JSON Export

## Scope

This phase extends the existing read-only graph query CLI with optional JSON file output.

- Both `query` and `traverse` accept `--output PATH`.
- Without `--output`, formatted JSON is written to stdout as before.
- With `--output`, parent directories are created and the result is written atomically using a temporary file and replacement.
- Output is UTF-8, sorted by key, Unicode-preserving, and ends with a newline.
- Traversal output retains relation identifiers, qualifiers, and evidence/provenance fields from the existing query API.

No graph mutation, identifier reconciliation, inferred relations, or database dependency is introduced.

## Usage

Query a gene by exact namespace-qualified identifier:

```powershell
python scripts/query_knowledge_graph.py --graph "data\knowledge_graph\materialized_human.json" query --identifier-namespace "NCBI Gene" --identifier-value 7157
```

Save query results:

```powershell
python scripts/query_knowledge_graph.py --graph "data\knowledge_graph\materialized_human.json" query --entity-type gene --name-contains TP53 --output "data\knowledge_graph\queries\tp53.json"
```

Traverse gene-to-protein/pathway relations and save the evidence-backed paths:

```powershell
python scripts/query_knowledge_graph.py --graph "data\knowledge_graph\materialized_human.json" traverse --start "gene:7157" --max-depth 3 --direction outgoing --relation-type gene_transcript --relation-type transcript_protein --relation-type protein_pathway --max-results 100 --output "data\knowledge_graph\queries\tp53_paths.json"
```

The output file is a JSON object. Query results contain `count` and `entities`; traversal results contain `paths`, `reached_entity_ids`, and traversal metadata. Every serialized traversal relation retains its evidence records.

## Validation

Run from the repository root in PowerShell:

```powershell
python -m compileall .\genome_knowledge .\scripts\query_knowledge_graph.py .\tests\test_knowledge_graph_query_cli.py
python -m unittest discover -s tests -p "test_knowledge_graph_query_cli.py" -v
python -m unittest discover -s tests -p "test_knowledge_graph_query.py" -v
python -m unittest discover -s tests -v
git status
```
