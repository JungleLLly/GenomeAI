# V3 Phase 3.4.3 — Reactome Pathway Ingestion

## Scope

Import local Reactome pathway metadata and optional NCBI Gene / UniProt
pathway mappings. The adapter creates Pathway, Gene, and Protein entities
plus evidence-backed Gene–Pathway and Protein–Pathway relations. It does
not infer causality, merge NCBI and Ensembl entities, or claim reaction-level
mechanisms.

The adapter is offline. Downloading the source files and recording the
actual release are separate acquisition steps.

## Source files

- `ReactomePathways.txt`: pathway stable ID, pathway name, species.
- `NCBI2Reactome_All_Levels.txt`: NCBI Gene ID, pathway stable ID, URL,
  pathway name, evidence code, species.
- `UniProt2Reactome_All_Levels.txt`: UniProt accession, pathway stable ID,
  URL, pathway name, evidence code, species.

The two mapping files are headerless TSV files. Plain TSV and TSV.GZ inputs
are accepted. The default species filter is `Homo sapiens`.

Official source directory: https://reactome.org/download/current/

## PowerShell example

```powershell
$Data = "E:\genomeGPT\genomeData\reactome"
New-Item -ItemType Directory -Force -Path $Data | Out-Null

python scripts/ingest_reactome_knowledge_graph.py `
  --pathways "$Data\ReactomePathways.txt" `
  --ncbi-mapping "$Data\NCBI2Reactome_All_Levels.txt" `
  --uniprot-mapping "$Data\UniProt2Reactome_All_Levels.txt" `
  --species "Homo sapiens" `
  --release "Reactome V99" `
  --output data\knowledge_graph\reactome_human.json
```

Replace the example release with the release actually downloaded. Use files
from the same release snapshot. The command writes graph JSON and a report.

## Graph semantics and provenance

- Reactome stable IDs are retained in the `Reactome` namespace.
- NCBI mappings create `gene:NCBI:{id}` entities and Gene–Pathway edges.
- UniProt mappings create `protein:UniProt:{accession}` entities and
  Protein–Pathway edges.
- Relations retain source database, deterministic source-row key, record URL,
  release, retrieval timestamp, and evidence code.
- Duplicate mappings do not duplicate edges.
- Referenced pathways absent from the metadata file are retained with an
  explicit `metadata_missing` attribute and counted in the report.

This phase does not reconcile NCBI Gene entities with Ensembl Gene entities.
It does not create Reaction entities or assert reaction-level mechanisms.

## Validation

Fixtures are synthetic; they test parser behavior and provenance, not live
data completeness.

```powershell
python -m compileall .\genome_knowledge .\scripts\ingest_reactome_knowledge_graph.py .\tests\test_reactome_knowledge_ingestion.py
python -m unittest discover -s tests -p "test_reactome_knowledge_ingestion.py" -v
python -m unittest discover -s tests -p "test_biological_knowledge_graph.py" -v
python -m unittest discover -s tests -v
```
