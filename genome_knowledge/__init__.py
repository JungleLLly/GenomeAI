"""Evidence-first biological knowledge graph and source adapters."""

from .graph import (
    BioEntity, BioEntityType, BioKnowledgeGraph, BioRelation, BioRelationType,
    EvidenceReference, ExternalIdentifier,
)
from .ncbi import NCBIIngestionReport, ingest_ncbi_gene_files
from .ensembl import EnsemblIngestionReport, ingest_ensembl_biomart
from .reactome import ReactomeIngestionReport, ingest_reactome_files
from .reconciliation import (
    EntityMatchCandidate, IdentifierConflict, ReconciliationReport,
    reconcile_entities,
)
from .integration import IntegrationGroup, GraphIntegrationPlan, plan_graph_integration
from .materialization import materialize_graph
from .validation import GraphIntegrityReport, ValidationFinding, validate_graph_integrity
from .snapshot import SnapshotExportResult, export_graph_snapshot, verify_graph_snapshot
from .query import GraphTraversalResult, TraversalPath, query_entities, traverse_graph
from .alignment import (
    GraphAlignmentPair, ModalityEntityBinding, build_graph_alignment_pairs,
)
from .alignment_dataset import (
    AlignmentDataset, AlignmentDatasetExample, build_alignment_dataset,
)

__all__ = [
    "BioEntity", "BioEntityType", "BioKnowledgeGraph", "BioRelation",
    "BioRelationType", "EvidenceReference", "ExternalIdentifier",
    "NCBIIngestionReport", "ingest_ncbi_gene_files",
    "EnsemblIngestionReport", "ingest_ensembl_biomart",
    "ReactomeIngestionReport", "ingest_reactome_files",
    "EntityMatchCandidate", "IdentifierConflict", "ReconciliationReport",
    "reconcile_entities",
    "IntegrationGroup", "GraphIntegrationPlan", "plan_graph_integration",
    "materialize_graph",
    "GraphIntegrityReport", "ValidationFinding", "validate_graph_integrity",
    "SnapshotExportResult", "export_graph_snapshot", "verify_graph_snapshot",
    "GraphTraversalResult", "TraversalPath", "query_entities", "traverse_graph",
    "GraphAlignmentPair", "ModalityEntityBinding", "build_graph_alignment_pairs",
    "AlignmentDataset", "AlignmentDatasetExample", "build_alignment_dataset",
]
