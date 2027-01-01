# V3 Phase 3.6.2 — Graph Alignment Dataset Builder

## Purpose

Convert the evidence-backed positive alignment pairs produced in Phase 3.6.1
into deterministic, split-assigned training metadata. This phase does not load
sequence payloads or train a model.

## Contract and safeguards

- Accepts only \`GraphAlignmentPair\` values from the Phase 3.6.1 builder.
- Every example must resolve to one allowed split (default: train,
  validation, test). Unknown split pairs are rejected unless record-level
  split assignments are supplied for both endpoints.
- Conflicting endpoint assignments and disagreement with the pair's declared
  split are rejected.
- A record ID cannot appear in more than one split across the dataset.
- Example IDs are stable SHA-256 hashes of canonical pair content and split.
- Duplicate pairs are idempotent; ordering and JSONL serialization are
  deterministic.
- Relation direction, identifiers, modality labels, qualifiers, and full
  evidence/provenance are preserved.
- No negative pairs, identity inference, sequence loading, tokenization,
  graph mutation, or model training is performed.

## Python usage

\`\`\`python
from genome_knowledge import (
    BioKnowledgeGraph, ModalityEntityBinding,
    build_graph_alignment_pairs, build_alignment_dataset,
)

graph = BioKnowledgeGraph.from_json(
    open("graph.json", encoding="utf-8").read()
)
bindings = [
    ModalityEntityBinding("dna-record-1", "dna", "gene:7157", "train"),
    ModalityEntityBinding(
        "rna-record-1", "rna", "transcript:ENST00000269305", "train"
    ),
]
pairs = build_graph_alignment_pairs(graph, bindings)
dataset = build_alignment_dataset(pairs)

print(dataset.split_counts)
with open("alignment_train.jsonl", "w", encoding="utf-8") as handle:
    handle.write(dataset.to_jsonl())
\`\`\`

For pairs with unknown split labels, pass a reviewed record-level mapping:

\`\`\`python
dataset = build_alignment_dataset(
    pairs,
    record_splits={
        "dna-record-1": "train",
        "rna-record-1": "train",
    },
)
\`\`\`

This mapping must come from the upstream dataset split manifest, not from
random assignment during pair generation.

## PowerShell validation

\`\`\`powershell
python -m compileall .\\genome_knowledge .\\tests\\test_alignment_dataset.py
python -m unittest discover -s tests -p "test_alignment_dataset.py" -v
python -m unittest discover -s tests -p "test_graph_alignment.py" -v
python -m unittest discover -s tests -p "test_biological_knowledge_graph.py" -v
python -m unittest discover -s tests -v
git status
\`\`\`
