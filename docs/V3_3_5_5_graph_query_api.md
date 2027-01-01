# V3 Phase 3.5.5 — Knowledge Graph Query and Traversal

## Scope

This phase adds read-only in-memory queries over a `BioKnowledgeGraph`:

- Filter entities by entity type, exact namespace-qualified external ID, and/or
  case-insensitive preferred-name/synonym substring.
- Traverse outgoing, incoming, or both directions with a maximum depth.
- Restrict traversal by relation type and destination entity type.
- Bound the number of returned paths.
- Preserve relation identifiers, qualifiers, and complete evidence/provenance
  records in serialized traversal paths.

Name matching is for discovery only. It is never used to reconcile or merge
entities. External identifier matching is exact and namespace-qualified.
Queries do not mutate the graph.

## Python API

```python
from genome_knowledge import (
    BioKnowledgeGraph, query_entities, traverse_graph,
)

graph = BioKnowledgeGraph.from_json(
    open("data/knowledge_graph/materialized_human.json", encoding="utf-8").read()
)

genes = query_entities(graph, entity_type="gene", name_contains="TP53", limit=20)
by_id = query_entities(
    graph, identifier_namespace="NCBI Gene", identifier_value="7157"
)

paths = traverse_graph(
    graph,
    start_entity_id="gene:7157",
    max_depth=3,
    direction="outgoing",
    relation_types=("gene_transcript", "transcript_protein", "protein_pathway"),
    target_entity_types=("protein", "pathway"),
    max_results=100,
)
print(paths.to_dict())
```

## Traversal semantics

- `outgoing`: follow stored source-to-target edges.
- `incoming`: follow stored target-to-source edges.
- `both`: follow either direction.
- `max_depth`: maximum number of edges in a path.
- `relation_types`: optional allow-list of relation types.
- `target_entity_types`: optional allow-list for entities emitted as results.
  Traversal may continue through an intermediate entity even if it is not in
  this allow-list.
- `max_results`: maximum number of emitted paths, not a unique-entity count.

Traversal uses breadth-first expansion, avoids repeated entities within an
individual path, and sorts output deterministically. A node may appear in
multiple paths when distinct evidence-backed routes reach it. Relation evidence
is serialized unchanged, including source database, source record ID, URL,
release, retrieval time, and evidence code when present.

## PowerShell smoke usage

The CLI supports both entity filtering and graph traversal after loading a graph
snapshot. For example:

\`\`\`powershell
python scripts/query_knowledge_graph.py --graph "data\\knowledge_graph\\materialized_human.json" query --entity-type gene --name-contains TP53

python scripts/query_knowledge_graph.py --graph "data\\knowledge_graph\\materialized_human.json" traverse --start "gene:7157" --max-depth 3 --direction outgoing --relation-type gene_transcript --relation-type transcript_protein --max-results 100
\`\`\`

```powershell
python -c "from genome_knowledge import BioKnowledgeGraph, traverse_graph; from pathlib import Path; g=BioKnowledgeGraph.from_json(Path(r'data\knowledge_graph\materialized_human.json').read_text(encoding='utf-8')); print(traverse_graph(g, 'gene:7157', max_depth=2).to_dict())"
```

## Validation

```powershell
python -m compileall .\genome_knowledge .\tests\test_knowledge_graph_query.py
python -m unittest discover -s tests -p "test_knowledge_graph_query.py" -v
python -m unittest discover -s tests -v
git status
```

The query API is read-only and does not infer missing biological relations,
change identifiers, repair the graph, or assess the scientific validity of
source assertions.
