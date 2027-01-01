# V3 Phase 3.5.4 — Graph Export and Reproducible Dataset Snapshots

## Purpose

Package a validated biological knowledge graph as a portable, deterministic
snapshot. A snapshot contains a canonical graph JSON file, a manifest with
counts and SHA-256 checksums, and an optional materialization audit manifest.

## Snapshot layout

- `graph.json`: canonical `BioKnowledgeGraph` serialization.
- `manifest.json`: format/schema versions, snapshot ID, graph SHA-256,
  entity/relation counts, caller-supplied dataset metadata, and optional audit
  file/checksum.
- `audit.json`: included only when a materialization audit is supplied.

No generation timestamp is injected. Identical graph, metadata, and audit
inputs produce identical snapshot IDs and deterministic file contents.
Metadata should record source database releases, taxon, reference assembly,
ingestion configuration, and upstream input checksums when those values are
known. The exporter does not invent missing provenance.

## PowerShell

Export a graph:

```powershell
python scripts/snapshot_knowledge_graph.py export `
  --input "data\knowledge_graph\materialized_human.json" `
  --output-dir "data\knowledge_graph\snapshots\human-v1" `
  --metadata "data\knowledge_graph\snapshot_metadata.json"
```

Include the materialization audit when available:

```powershell
python scripts/snapshot_knowledge_graph.py export `
  --input "data\knowledge_graph\materialized_human.json" `
  --audit "data\knowledge_graph\materialization_audit.json" `
  --output-dir "data\knowledge_graph\snapshots\human-v1"
```

Verify a snapshot:

```powershell
python scripts/snapshot_knowledge_graph.py verify `
  --snapshot-dir "data\knowledge_graph\snapshots\human-v1"
```

Verification checks the manifest identity, graph and audit hashes, entity and
relation counts, graph invariants, and optional materialization audit
consistency. Exit code is 0 for a valid snapshot and 1 for failed verification.

## Safety and limitations

Snapshot export never changes graph entities, identifiers, relations, or
evidence. It does not infer biological facts, repair invalid graphs, or prove
that upstream source records remain scientifically current. SHA-256 provides
integrity checking, not authenticity or digital signatures. Store upstream
source checksums and release identifiers in caller-supplied metadata for
reproducibility across source refreshes.
