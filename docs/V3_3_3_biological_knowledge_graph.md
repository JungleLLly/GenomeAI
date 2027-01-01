# V3 Phase 3.3 — Evidence-first Biological Knowledge Graph

## Scope

This phase introduces a dependency-free, typed in-memory graph contract. It
does not download, infer, or claim biological associations. Every relation
must carry at least one traceable evidence reference. External identifiers are
stored as namespace-qualified strings without implicit cross-database mapping.

## Entity types

- Gene: NCBI Gene identifiers (namespace example: `NCBI Gene`).
- Transcript: Ensembl transcript identifiers (example: `Ensembl`).
- Protein: UniProt accessions (example: `UniProt`).
- Disease: MONDO or other declared disease namespaces.
- Pathway: Reactome or other declared pathway namespaces.

The namespaces above are examples, not enforced defaults. The library does
not verify identifier existence against remote services.

## Typed relationships

Supported directed edge types and endpoints:

| Relation | Source | Target |
|---|---|---|
| gene_transcript | Gene | Transcript |
| transcript_protein | Transcript | Protein |
| protein_disease | Protein | Disease |
| gene_pathway | Gene | Pathway |
| protein_pathway | Protein | Pathway |

Each edge requires one or more `EvidenceReference` entries containing a
source database, source record ID, and at least one locator (URL, PMID, DOI).
Release, retrieval timestamp, evidence code, and assertion text are optional.

## API

```python
from genome_knowledge import (
    BioEntity, BioEntityType, BioKnowledgeGraph,
    BioRelation, BioRelationType, EvidenceReference, ExternalIdentifier,
)

gene = BioEntity(
    entity_id="gene:1",
    entity_type=BioEntityType.GENE,
    identifiers=(ExternalIdentifier("NCBI Gene", "1"),),
)
transcript = BioEntity(
    entity_id="transcript:1",
    entity_type=BioEntityType.TRANSCRIPT,
    identifiers=(ExternalIdentifier("Ensembl", "ENST000001"),),
)
evidence = EvidenceReference(
    source_database="ExampleDB",
    source_record_id="record-123",
    source_url="https://example.org/record-123",
)
graph = BioKnowledgeGraph(entities=[gene, transcript])
graph.add_relation(BioRelation(
    relation_id="edge-1",
    relation_type=BioRelationType.GENE_TRANSCRIPT,
    source_id=gene.entity_id,
    target_id=transcript.entity_id,
    evidence=(evidence,),
))
```

## Integrity and serialization

The graph validates endpoint existence, relation endpoint types, unique IDs,
non-empty external identifiers, and mandatory evidence. Exact duplicate
entities/relations are idempotent; conflicting IDs are rejected. Queries
include `get_entity`, `relations_for`, and `neighbors`. Deterministic JSON
serialization uses schema version `1.0`.

## Deliberate limitations

This phase does not include database ingestion pipelines, ontology reasoning,
entity resolution, confidence scoring, evidence ranking, or graph database
persistence. Those require explicit source-specific mappings and validation
against authoritative releases. A relation represents a sourced assertion,
not necessarily causality or clinical validity.

## Validation

```powershell
python -m compileall .\\genome_knowledge .\\tests\\test_biological_knowledge_graph.py
python -m unittest discover -s tests -p "test_biological_knowledge_graph.py" -v
python -m unittest discover -s tests -v
```
