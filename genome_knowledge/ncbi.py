from __future__ import annotations

import csv
from dataclasses import dataclass
import gzip
import hashlib
import io
from pathlib import Path
from typing import TextIO

from .graph import (
    BioEntity,
    BioEntityType,
    BioKnowledgeGraph,
    BioRelation,
    BioRelationType,
    EvidenceReference,
    ExternalIdentifier,
)


NCBI_GENE_INFO_URL = "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/"
NCBI_GENE2ENSEMBL_URL = "https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene2ensembl.gz"


@dataclass(frozen=True)
class NCBIIngestionReport:
    tax_id: str
    gene_rows: int
    mapping_rows: int
    genes_added: int
    transcripts_added: int
    proteins_added: int
    gene_transcript_edges_added: int
    transcript_protein_edges_added: int
    skipped_taxonomy_rows: int
    skipped_unmapped_rows: int


def _open_text(source: str | Path | TextIO):
    if hasattr(source, "read"):
        return source, False
    path = Path(source)
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline=""), True
    return path.open("r", encoding="utf-8", newline=""), True


def _reader(source: str | Path | TextIO):
    handle, should_close = _open_text(source)
    try:
        # NCBI tabular files prefix the header with '#'.
        first = handle.readline()
        while first and not first.strip():
            first = handle.readline()
        if not first:
            raise ValueError("NCBI input file is empty.")
        header = first.rstrip("\r\n").lstrip("#").split("\t")
        reader = csv.DictReader(handle, fieldnames=header, delimiter="\t")
        for row in reader:
            if row and any(value and value.strip() for value in row.values()):
                yield row
    finally:
        if should_close:
            handle.close()


def _stable_relation_id(relation_type: str, source_id: str, target_id: str) -> str:
    raw = f"{relation_type}|{source_id}|{target_id}".encode("utf-8")
    return f"ncbi:{hashlib.sha256(raw).hexdigest()[:24]}"


def _evidence(
    source_database: str,
    record_id: str,
    source_url: str,
    release: str | None,
    retrieved_at: str | None,
) -> EvidenceReference:
    return EvidenceReference(
        source_database=source_database,
        source_record_id=record_id,
        source_url=source_url,
        release=release,
        retrieved_at=retrieved_at,
        assertion="Imported from an NCBI public tab-delimited source record.",
    )


def ingest_ncbi_gene_files(
    gene_info: str | Path | TextIO,
    gene2ensembl: str | Path | TextIO,
    *,
    tax_id: str = "9606",
    release: str | None = None,
    retrieved_at: str | None = None,
    gene_info_url: str = NCBI_GENE_INFO_URL,
    gene2ensembl_url: str = NCBI_GENE2ENSEMBL_URL,
) -> tuple[BioKnowledgeGraph, NCBIIngestionReport]:
    """Build an evidence-backed graph from NCBI gene_info and gene2ensembl.

    Inputs may be plain TSV paths, gzip-compressed paths, or open text streams.
    No network access or identifier remapping is performed by this function.
    """
    if not tax_id.strip():
        raise ValueError("tax_id must be non-empty.")

    graph = BioKnowledgeGraph()
    gene_rows = 0
    mapping_rows = 0
    skipped_taxonomy_rows = 0
    skipped_unmapped_rows = 0
    genes_added = transcripts_added = proteins_added = 0
    gene_transcript_edges_added = transcript_protein_edges_added = 0

    for row in _reader(gene_info):
        if row.get("tax_id") != tax_id:
            skipped_taxonomy_rows += 1
            continue
        gene_id = (row.get("GeneID") or "").strip()
        if not gene_id or gene_id == "0":
            continue
        gene_rows += 1
        entity_id = f"gene:NCBI:{gene_id}"
        identifiers = [ExternalIdentifier("NCBI Gene", gene_id)]
        if row.get("Symbol") and row["Symbol"] not in {"-", "NEWENTRY"}:
            symbol = row["Symbol"].strip()
        else:
            symbol = None
        synonyms = tuple(
            item for item in (row.get("Synonyms") or "").split("|")
            if item and item != "-"
        )
        attributes = {
            key: row[key] for key in ("chromosome", "map_location", "type_of_gene", "description")
            if row.get(key) and row[key] != "-"
        }
        graph.add_entity(BioEntity(
            entity_id=entity_id,
            entity_type=BioEntityType.GENE,
            identifiers=tuple(identifiers),
            preferred_name=symbol,
            synonyms=synonyms,
            attributes=attributes,
        ))
        genes_added += 1

    seen_transcripts: set[str] = set()
    seen_proteins: set[str] = set()
    seen_gene_transcript: set[tuple[str, str]] = set()
    seen_transcript_protein: set[tuple[str, str]] = set()

    for row in _reader(gene2ensembl):
        if row.get("tax_id") != tax_id:
            skipped_taxonomy_rows += 1
            continue
        mapping_rows += 1
        gene_id = (row.get("GeneID") or "").strip()
        if not gene_id or gene_id == "0":
            skipped_unmapped_rows += 1
            continue

        gene_entity_id = f"gene:NCBI:{gene_id}"
        if gene_entity_id not in graph.entities:
            graph.add_entity(BioEntity(
                entity_id=gene_entity_id,
                entity_type=BioEntityType.GENE,
                identifiers=(ExternalIdentifier("NCBI Gene", gene_id),),
            ))
            genes_added += 1

        ensembl_gene = (row.get("Ensembl_gene_identifier") or "").strip()
        ensembl_rna = (row.get("Ensembl_rna_identifier") or "").strip()
        refseq_rna = (row.get("RNA_nucleotide_accession.version") or "").strip()
        ensembl_protein = (row.get("Ensembl_protein_identifier") or "").strip()
        ncbi_protein = (row.get("protein_accession.version") or "").strip()

        if ensembl_gene and ensembl_gene != "-":
            gene = graph.entities[gene_entity_id]
            ids = tuple(sorted(
                set(gene.identifiers + (ExternalIdentifier("Ensembl Gene", ensembl_gene),)),
                key=lambda item: (item.namespace, item.value),
            ))
            graph.entities[gene_entity_id] = BioEntity(
                entity_id=gene.entity_id,
                entity_type=gene.entity_type,
                identifiers=ids,
                preferred_name=gene.preferred_name,
                synonyms=gene.synonyms,
                attributes=gene.attributes,
            )

        if not ((ensembl_rna and ensembl_rna != "-") or (refseq_rna and refseq_rna != "-")):
            skipped_unmapped_rows += 1
            continue

        if ensembl_rna and ensembl_rna != "-":
            transcript_key = ("Ensembl", ensembl_rna)
            transcript_id = f"transcript:Ensembl:{ensembl_rna}"
            transcript_identifiers = [ExternalIdentifier("Ensembl Transcript", ensembl_rna)]
            if refseq_rna and refseq_rna != "-":
                transcript_identifiers.append(ExternalIdentifier("RefSeq RNA", refseq_rna))
        else:
            transcript_key = ("RefSeq", refseq_rna)
            transcript_id = f"transcript:RefSeq:{refseq_rna}"
            transcript_identifiers = [ExternalIdentifier("RefSeq RNA", refseq_rna)]

        if transcript_id not in graph.entities:
            graph.add_entity(BioEntity(
                entity_id=transcript_id,
                entity_type=BioEntityType.TRANSCRIPT,
                identifiers=tuple(transcript_identifiers),
            ))
            transcripts_added += 1
        else:
            existing = graph.entities[transcript_id]
            merged_ids = tuple(sorted(
                set(existing.identifiers + tuple(transcript_identifiers)),
                key=lambda item: (item.namespace, item.value),
            ))
            graph.entities[transcript_id] = BioEntity(
                entity_id=existing.entity_id,
                entity_type=existing.entity_type,
                identifiers=merged_ids,
                preferred_name=existing.preferred_name,
                synonyms=existing.synonyms,
                attributes=existing.attributes,
            )
        gene_transcript_key = (gene_entity_id, transcript_id)
        if gene_transcript_key not in seen_gene_transcript:
            graph.add_relation(BioRelation(
                relation_id=_stable_relation_id("gene_transcript", gene_entity_id, transcript_id),
                relation_type=BioRelationType.GENE_TRANSCRIPT,
                source_id=gene_entity_id,
                target_id=transcript_id,
                evidence=(_evidence(
                    "NCBI gene2ensembl",
                    f"{tax_id}:{gene_id}:{refseq_rna}:{ncbi_protein}:{ensembl_rna}",
                    gene2ensembl_url, release, retrieved_at,
                ),),
            ))
            seen_gene_transcript.add(gene_transcript_key)
            gene_transcript_edges_added += 1

        if (ensembl_protein and ensembl_protein != "-") or (ncbi_protein and ncbi_protein != "-"):
            if ensembl_protein and ensembl_protein != "-":
                protein_id = f"protein:Ensembl:{ensembl_protein}"
                protein_identifiers = [ExternalIdentifier("Ensembl Protein", ensembl_protein)]
                if ncbi_protein and ncbi_protein != "-":
                    protein_identifiers.append(ExternalIdentifier("NCBI Protein", ncbi_protein))
            else:
                protein_id = f"protein:NCBI:{ncbi_protein}"
                protein_identifiers = [ExternalIdentifier("NCBI Protein", ncbi_protein)]
            if protein_id not in graph.entities:
                graph.add_entity(BioEntity(
                    entity_id=protein_id,
                    entity_type=BioEntityType.PROTEIN,
                    identifiers=tuple(protein_identifiers),
                ))
                proteins_added += 1
            if (transcript_id, protein_id) not in seen_transcript_protein:
                graph.add_relation(BioRelation(
                    relation_id=_stable_relation_id("transcript_protein", transcript_id, protein_id),
                    relation_type=BioRelationType.TRANSCRIPT_PROTEIN,
                    source_id=transcript_id,
                    target_id=protein_id,
                    evidence=(_evidence(
                        "NCBI gene2ensembl",
                        f"{tax_id}:{gene_id}:{refseq_rna}:{ncbi_protein}:{ensembl_rna}",
                        gene2ensembl_url, release, retrieved_at,
                    ),),
                ))
                seen_transcript_protein.add((transcript_id, protein_id))
                transcript_protein_edges_added += 1

    report = NCBIIngestionReport(
        tax_id=tax_id,
        gene_rows=gene_rows,
        mapping_rows=mapping_rows,
        genes_added=genes_added,
        transcripts_added=transcripts_added,
        proteins_added=proteins_added,
        gene_transcript_edges_added=gene_transcript_edges_added,
        transcript_protein_edges_added=transcript_protein_edges_added,
        skipped_taxonomy_rows=skipped_taxonomy_rows,
        skipped_unmapped_rows=skipped_unmapped_rows,
    )
    return graph, report
