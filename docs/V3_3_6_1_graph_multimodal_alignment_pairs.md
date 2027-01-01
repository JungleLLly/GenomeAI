# V3 Phase 3.6.1 — Evidence-backed Graph-to-Modality Alignment Pairs

## Purpose

Create a deterministic bridge between the evidence-first biological knowledge
graph and the DNA/RNA/Protein/Text record collections. This is the first
integration step: it turns explicitly approved record-to-entity bindings and
existing evidence-backed graph relations into directed positive alignment
pairs.

## Contract

- `ModalityEntityBinding` links one modality record ID to one existing graph
  entity ID. The binding must be supplied by an upstream audited mapping step.
- The builder uses graph entity IDs and relation endpoints exactly. It does
  not infer identity from names, synonyms, sequence similarity, or text.
- A relation from entity A to entity B produces pairs from records bound to A
  to records bound to B. Relation direction is preserved.
- Every pair retains relation ID/type, qualifiers, and complete evidence.
- Cross-modal pairs are the default. Same-modality pairs require explicit
  opt-in.
- Duplicate bindings are idempotent and output ordering is deterministic.
- Pairs whose two known split labels disagree are excluded. If either split
  is unknown, the pair remains unassigned (`split=None`) and must be
  explicitly assigned/audited before training.
- This phase builds positive pairs only. It does not invent negative pairs,
  train encoders, mutate the graph, or claim that the fusion model has learned
  biological alignment.

## Python usage

```python
from genome_knowledge import (
    BioKnowledgeGraph, ModalityEntityBinding, build_graph_alignment_pairs,
)

graph = BioKnowledgeGraph.from_json(open("graph.json", encoding="utf-8").read())
bindings = [
    ModalityEntityBinding("dna-record-1", "dna", "gene:7157", split="train"),
    ModalityEntityBinding("rna-record-1", "rna", "transcript:ENST00000269305", split="train"),
    ModalityEntityBinding("protein-record-1", "protein", "protein:P04637", split="train"),
]
pairs = build_graph_alignment_pairs(graph, bindings)
for pair in pairs:
    print(pair.to_dict())
```

The example bindings are explicit inputs, not automatic ID mapping rules. A
later phase will build and validate source-specific bindings from normalized
sequence/text records and reviewed identifier mappings.

## Validation (PowerShell)

```powershell
python -m compileall .\genome_knowledge .\tests\test_graph_alignment.py
python -m unittest discover -s tests -p "test_graph_alignment.py" -v
python -m unittest discover -s tests -p "test_biological_knowledge_graph.py" -v
python -m unittest discover -s tests -v
git status
```
