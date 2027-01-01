"""Evidence-first biological knowledge graph and source adapters."""

from .graph import (
    BioEntity,
    BioEntityType,
    BioKnowledgeGraph,
    BioRelation,
    BioRelationType,
    EvidenceReference,
    ExternalIdentifier,
)
from .ncbi import NCBIIngestionReport, ingest_ncbi_gene_files
from .ensembl import EnsemblIngestionReport, ingest_ensembl_biomart

__all__ = [
    "BioEntity",
    "BioEntityType",
    "BioKnowledgeGraph",
    "BioRelation",
    "BioRelationType",
    "EvidenceReference",
    "ExternalIdentifier",
    "NCBIIngestionReport",
    "ingest_ncbi_gene_files",
    "EnsemblIngestionReport",
    "ingest_ensembl_biomart",
]
