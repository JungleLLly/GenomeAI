# V3 Phase 3.4.2 — Ensembl BioMart Ingestion and Cross-Database ID Mapping

## Scope

This increment imports a locally downloaded Ensembl BioMart TSV or TSV.GZ export.
It creates Gene, Transcript, and Protein entities with evidence-backed
Gene–Transcript and Transcript–Protein relations. An Ensembl Gene entity retains
the NCBI Gene ID as a namespace-qualified external identifier when BioMart
provides one. This supports exact cross-database matching without silently
merging entities or assuming identifiers are interchangeable.

The adapter performs no network access. Downloading and release/checksum
verification remain separate acquisition steps.

## BioMart export attributes

Select the Ensembl Genes dataset for the intended organism and export:

- Gene stable ID
- Transcript stable ID
- Protein stable ID
- Gene name
- Gene type
- Transcript type
- Chromosome/scaffold name
- Gene start (bp)
- Gene end (bp)
- Strand
- NCBI gene (formerly Entrezgene) ID

Rows without transcript IDs still contribute Gene entities. Rows without
protein IDs do not create Protein entities. The NCBI Gene ID attribute may not
be available for every organism or release.

## Run on Windows PowerShell

Save the BioMart export locally, for example at
E:\genomeGPT\genomeData\ensembl\human_biomart.tsv.gz, and record its actual
Ensembl release and download date.

```powershell
python scripts/ingest_ensembl_biomart.py `
  --input E:\genomeGPT\genomeData\ensembl\human_biomart.tsv.gz `
  --release "Ensembl 113" `
  --output data\knowledge_graph\ensembl_human.json
```

Replace the example release with the release actually downloaded. The command
writes graph JSON and a separate report JSON.

## Cross-database matching

Inspect each Gene entity's identifiers for both namespaces:

- Ensembl Gene: stable Ensembl gene identifier.
- NCBI Gene: NCBI Gene ID exported by BioMart.

A later reconciliation stage can join records on the exact namespace/value
pair. This phase does not merge independently ingested graph entities, resolve
one-to-many conflicts, or infer missing identifiers. Those policies require
an audited reconciliation step.

## Provenance and validation

Each imported relation records Ensembl BioMart as its source database, a
deterministic SHA-256-derived source-row key, source URL, release, and retrieval
timestamp. Duplicate rows do not duplicate entities or edges. The report
counts distinct Ensembl Gene–NCBI Gene mapping pairs.

Tests use synthetic BioMart TSV fixtures; they do not download live records or
claim production data completeness.

```powershell
python -m compileall .\genome_knowledge .\scripts\ingest_ensembl_biomart.py .\tests\test_ensembl_knowledge_ingestion.py
python -m unittest discover -s tests -p "test_ensembl_knowledge_ingestion.py" -v
python -m unittest discover -s tests -p "test_biological_knowledge_graph.py" -v
python -m unittest discover -s tests -v
```
