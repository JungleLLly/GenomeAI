# V3 Phase 3.4.1 — NCBI Gene Knowledge Ingestion

## Scope

This increment adds a local-file ingestion adapter for the official NCBI
`gene_info` and `gene2ensembl.gz` tab-delimited datasets. It creates Gene,
Transcript, and Protein entities and evidence-backed Gene–Transcript and
Transcript–Protein edges.

This adapter does not make network requests. Downloading, checksum
verification, and ingestion are separate reproducible steps. It does not
ingest disease or pathway associations.

## Inputs

- `gene_info`: taxon-specific file from the NCBI Gene `GENE_INFO` FTP area.
- `gene2ensembl.gz`: NCBI Gene cross-reference mapping file.

Files may be plain UTF-8 TSV, gzip-compressed TSV, or open text streams.
The default taxonomy is human (`tax_id=9606`); set another taxonomy explicitly
when processing another organism. Nonmatching taxonomy rows are skipped.

## Mapping policy

- NCBI GeneID becomes the canonical internal Gene ID.
- Ensembl Gene IDs are retained as an additional namespace-qualified identifier.
- Ensembl transcript IDs are preferred when present; otherwise RefSeq RNA
  accessions identify the transcript.
- Ensembl protein IDs are preferred when present; otherwise NCBI protein
  accessions identify the protein.
- RefSeq RNA, NCBI protein, and Ensembl cross-references are retained as
  identifiers when present.
- Missing transcript or protein mappings do not produce fabricated entities.
- Repeated mapping rows do not duplicate the same directed relationship.
- Gene-to-transcript edges are keyed by the pair, so a transcript referenced
  by more than one gene does not silently lose an association.

Every imported edge carries source database, source record key, source URL,
release (when supplied), and retrieval timestamp (when supplied). The source
record key is provenance metadata; the adapter does not claim that the whole
source file is a single PMID/DOI citation.

## API

```python
from genome_knowledge import ingest_ncbi_gene_files

graph, report = ingest_ncbi_gene_files(
    "data/ncbi/gene_info",
    "data/ncbi/gene2ensembl.gz",
    tax_id="9606",
    release="NCBI Gene release identifier",
    retrieved_at="2027-01-01T00:00:00Z",
)
print(report)
print(graph.to_json())
```

## CLI

```powershell
python scripts/ingest_ncbi_knowledge_graph.py `
  --gene-info E:\\genomeGPT\\genomeData\\ncbi_gene\\Homo_sapiens.gene_info.gz `
  --gene2ensembl E:\\genomeGPT\\genomeData\\ncbi_gene\\gene2ensembl.gz `
  --tax-id 9606 `
  --release "NCBI Gene release [replace with actual release]" `
  --output data\\knowledge_graph\\ncbi_human.json
```

The input paths and release string above are examples. Supply files you have
actually downloaded and record their real release/checksum. The output graph
and a JSON import report are written separately.

## Validation

```powershell
python -m compileall .\\genome_knowledge .\\scripts\\ingest_ncbi_knowledge_graph.py .\\tests\\test_ncbi_knowledge_ingestion.py
python -m unittest discover -s tests -p "test_ncbi_knowledge_ingestion.py" -v
python -m unittest discover -s tests -p "test_biological_knowledge_graph.py" -v
python -m unittest discover -s tests -v
```

Tests use synthetic miniature TSV fixtures; they do not download production
NCBI files and make no claim about the number of records in a live release.
