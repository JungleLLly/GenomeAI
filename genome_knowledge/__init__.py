"""Evidence-first biological knowledge graph and source adapters."""

from .graph import (
    BioEntity, BioEntityType, BioKnowledgeGraph, BioRelation, BioRelationType,
    EvidenceReference, ExternalIdentifier,
)
from .ncbi import NCBIIngestionReport, ingest_ncbi_gene_files
from .ensembl import EnsemblIngestionReport, ingest_ensembl_biomart
from .reactome import ReactomeIngestionReport, ingest_reactome_files

__all__ = [
    "BioEntity", "BioEntityType", "BioKnowledgeGraph", "BioRelation",
    "BioRelationType", "EvidenceReference", "ExternalIdentifier",
    "NCBIIngestionReport", "ingest_ncbi_gene_files",
    "EnsemblIngestionReport", "ingest_ensembl_biomart",
    "ReactomeIngestionReport", "ingest_reactome_files",
]
