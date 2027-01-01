from __future__ import annotations

import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
from typing import TextIO

from .graph import (
    BioEntity, BioEntityType, BioKnowledgeGraph, BioRelation, BioRelationType,
    EvidenceReference, ExternalIdentifier,
)

REACTOME_DOWNLOAD_BASE = "https://reactome.org/download/current/"
REACTOME_PATHWAYS_URL = REACTOME_DOWNLOAD_BASE + "ReactomePathways.txt"
REACTOME_NCBI_MAPPING_URL = REACTOME_DOWNLOAD_BASE + "NCBI2Reactome_All_Levels.txt"
REACTOME_UNIPROT_MAPPING_URL = REACTOME_DOWNLOAD_BASE + "UniProt2Reactome_All_Levels.txt"


@dataclass(frozen=True)
class ReactomeIngestionReport:
    species: str
    pathway_rows_read: int
    ncbi_mapping_rows_read: int
    uniprot_mapping_rows_read: int
    pathways_added: int
    genes_added: int
    proteins_added: int
    gene_pathway_edges_added: int
    protein_pathway_edges_added: int
    skipped_species_rows: int
    skipped_invalid_mapping_rows: int
    mapping_pathways_missing_metadata: int


def _open_text(source: str | Path | TextIO):
    if hasattr(source, "read"):
        return source, False
    path = Path(source)
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", newline=""), True
    return path.open("r", encoding="utf-8-sig", newline=""), True


def _row_key(row: list[str]) -> str:
    raw = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    return "row:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _read_tsv(source: str | Path | TextIO):
    handle, should_close = _open_text(source)
    try:
        reader = csv.reader(handle, delimiter="\t")
        for row in reader:
            if row and any(value.strip() for value in row):
                yield [value.strip() for value in row]
    finally:
        if should_close:
            handle.close()


def _mapping_rows(
    source: str | Path | TextIO | None,
    *,
    species: str,
    source_database: str,
    source_url: str,
):
    if source is None:
        return
    for row in _read_tsv(source):
        if len(row) < 6:
            yield ("invalid", row)
            continue
        external_id, pathway_id, record_url, pathway_name, evidence_code, row_species = row[:6]
        if row_species != species:
            yield ("species", row)
            continue
        if not external_id or external_id == "-" or not pathway_id or pathway_id == "-":
            yield ("invalid", row)
            continue
        yield ("mapping", {
            "external_id": external_id,
            "pathway_id": pathway_id,
            "record_url": record_url or f"https://reactome.org/content/detail/{pathway_id}",
            "pathway_name": pathway_name,
            "evidence_code": evidence_code or None,
            "source_database": source_database,
            "source_url": source_url,
            "row": row,
        })


def ingest_reactome_files(
    pathways: str | Path | TextIO,
    *,
    ncbi_mapping: str | Path | TextIO | None = None,
    uniprot_mapping: str | Path | TextIO | None = None,
    species: str = "Homo sapiens",
    release: str,
    retrieved_at: str | None = None,
    pathways_url: str = REACTOME_PATHWAYS_URL,
    ncbi_mapping_url: str = REACTOME_NCBI_MAPPING_URL,
    uniprot_mapping_url: str = REACTOME_UNIPROT_MAPPING_URL,
) -> tuple[BioKnowledgeGraph, ReactomeIngestionReport]:
    """Import local Reactome pathway metadata and optional NCBI/UniProt mappings.

    Reactome's public mapping files are headerless six-column TSV files:
    external identifier, Reactome stable ID, URL, event name, evidence code,
    and species. No network access or implicit ID reconciliation is performed.
    """
    if not species.strip():
        raise ValueError("species must be non-empty.")
    if not release.strip():
        raise ValueError("release must be non-empty.")
    if not pathways_url.strip():
        raise ValueError("pathways_url must be non-empty.")

    graph = BioKnowledgeGraph()
    pathway_names: dict[str, str] = {}
    pathway_species: dict[str, str] = {}
    pathway_rows_read = skipped_species = skipped_invalid = 0
    for row in _read_tsv(pathways):
        if len(row) < 3:
            skipped_invalid += 1
            continue
        pathway_id, pathway_name, row_species = row[:3]
        if row_species != species:
            skipped_species += 1
            continue
        if not pathway_id or pathway_id == "-" or not pathway_name:
            skipped_invalid += 1
            continue
        pathway_rows_read += 1
        pathway_names[pathway_id] = pathway_name
        pathway_species[pathway_id] = row_species

    for pathway_id in sorted(pathway_names):
        graph.add_entity(BioEntity(
            entity_id=f"pathway:Reactome:{pathway_id}",
            entity_type=BioEntityType.PATHWAY,
            identifiers=(ExternalIdentifier("Reactome", pathway_id),),
            preferred_name=pathway_names[pathway_id],
            attributes={"species": pathway_species[pathway_id]},
        ))

    counts = {
        "ncbi_rows": 0, "uniprot_rows": 0, "genes": 0, "proteins": 0,
        "gene_edges": 0, "protein_edges": 0, "missing_metadata": 0,
    }
    seen_edges: set[tuple[str, str, str]] = set()
    seen_missing: set[str] = set()

    sources = (
        (ncbi_mapping, "NCBI2Reactome", ncbi_mapping_url, "gene", "NCBI Gene",
         BioEntityType.GENE, BioRelationType.GENE_PATHWAY, "gene:NCBI:"),
        (uniprot_mapping, "UniProt2Reactome", uniprot_mapping_url, "protein", "UniProt",
         BioEntityType.PROTEIN, BioRelationType.PROTEIN_PATHWAY, "protein:UniProt:"),
    )
    for source, db_name, db_url, entity_kind, namespace, entity_type, relation_type, prefix in sources:
        for status, item in _mapping_rows(
            source, species=species, source_database=db_name, source_url=db_url
        ) or ():
            if status == "species":
                skipped_species += 1
                continue
            if status == "invalid":
                skipped_invalid += 1
                continue
            if entity_kind == "gene":
                counts["ncbi_rows"] += 1
            else:
                counts["uniprot_rows"] += 1

            external_id = item["external_id"]
            pathway_id = item["pathway_id"]
            pathway_entity_id = f"pathway:Reactome:{pathway_id}"
            if pathway_entity_id not in graph.entities:
                name = item["pathway_name"] or pathway_id
                graph.add_entity(BioEntity(
                    entity_id=pathway_entity_id,
                    entity_type=BioEntityType.PATHWAY,
                    identifiers=(ExternalIdentifier("Reactome", pathway_id),),
                    preferred_name=name,
                    attributes={"species": species, "metadata_missing": True},
                ))
                if pathway_id not in seen_missing:
                    counts["missing_metadata"] += 1
                    seen_missing.add(pathway_id)

            entity_id = f"{prefix}{external_id}"
            if entity_id not in graph.entities:
                graph.add_entity(BioEntity(
                    entity_id=entity_id,
                    entity_type=entity_type,
                    identifiers=(ExternalIdentifier(namespace, external_id),),
                ))
                counts["genes" if entity_kind == "gene" else "proteins"] += 1

            edge_key = (relation_type.value, entity_id, pathway_entity_id)
            if edge_key in seen_edges:
                continue
            evidence = EvidenceReference(
                source_database=db_name,
                source_record_id=_row_key(item["row"]),
                source_url=item["record_url"],
                release=release,
                retrieved_at=retrieved_at,
                evidence_code=item["evidence_code"],
                assertion=f"Imported {entity_kind}-to-pathway mapping from Reactome.",
            )
            relation_id = "reactome:" + hashlib.sha256(
                "|".join(edge_key).encode("utf-8")
            ).hexdigest()[:24]
            graph.add_relation(BioRelation(
                relation_id=relation_id,
                relation_type=relation_type,
                source_id=entity_id,
                target_id=pathway_entity_id,
                evidence=(evidence,),
            ))
            seen_edges.add(edge_key)
            counts["gene_edges" if entity_kind == "gene" else "protein_edges"] += 1

    report = ReactomeIngestionReport(
        species=species,
        pathway_rows_read=pathway_rows_read,
        ncbi_mapping_rows_read=counts["ncbi_rows"],
        uniprot_mapping_rows_read=counts["uniprot_rows"],
        pathways_added=sum(1 for e in graph.entities.values() if e.entity_type == BioEntityType.PATHWAY),
        genes_added=counts["genes"],
        proteins_added=counts["proteins"],
        gene_pathway_edges_added=counts["gene_edges"],
        protein_pathway_edges_added=counts["protein_edges"],
        skipped_species_rows=skipped_species,
        skipped_invalid_mapping_rows=skipped_invalid,
        mapping_pathways_missing_metadata=counts["missing_metadata"],
    )
    return graph, report
