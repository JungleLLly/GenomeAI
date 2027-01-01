from __future__ import annotations

import csv
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import re
from typing import TextIO

from .graph import BioEntity, BioEntityType, BioKnowledgeGraph, BioRelation, BioRelationType, EvidenceReference, ExternalIdentifier

ENSEMBL_BIOMART_URL = "https://www.ensembl.org/biomart/martview/"


@dataclass(frozen=True)
class EnsemblIngestionReport:
    rows_read: int
    genes_added: int
    transcripts_added: int
    proteins_added: int
    gene_transcript_edges_added: int
    transcript_protein_edges_added: int
    ncbi_gene_mapping_pairs: int
    genes_without_ncbi_gene_id: int
    rows_without_gene_id: int
    rows_without_transcript_id: int


_ALIASES = {
    "genestableid": "gene_id",
    "genestableidversion": "gene_id_version",
    "transcriptstableid": "transcript_id",
    "transcriptstableidversion": "transcript_id_version",
    "proteinstableid": "protein_id",
    "proteinstableidversion": "protein_id_version",
    "genename": "gene_name",
    "genetype": "gene_biotype",
    "transcripttype": "transcript_biotype",
    "chromosomescaffoldname": "chromosome",
    "genestartbp": "gene_start",
    "geneendbp": "gene_end",
    "strand": "strand",
    "ncbigeneformerlyentrezgeneid": "ncbi_gene_id",
    "entrezgeneid": "ncbi_gene_id",
    "ncbigeneid": "ncbi_gene_id",
}


def _open_text(source: str | Path | TextIO):
    if hasattr(source, "read"):
        return source, False
    path = Path(source)
    if path.suffix.lower() == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig", newline=""), True
    return path.open("r", encoding="utf-8-sig", newline=""), True


def _row_key(row: dict[str, str]) -> str:
    raw = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return "row:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _relation_id(kind: str, source: str, target: str) -> str:
    raw = f"{kind}|{source}|{target}".encode("utf-8")
    return "ensembl:" + hashlib.sha256(raw).hexdigest()[:24]


def _split_ids(value: str) -> tuple[str, ...]:
    return tuple(sorted({part.strip() for part in re.split(r"[;,|]", value or "")
                         if part.strip() and part.strip() != "-"}))


def ingest_ensembl_biomart(
    source: str | Path | TextIO,
    *,
    release: str,
    retrieved_at: str | None = None,
    source_url: str = ENSEMBL_BIOMART_URL,
) -> tuple[BioKnowledgeGraph, EnsemblIngestionReport]:
    """Import a local Ensembl BioMart TSV/TSV.GZ export without network access."""
    if not release.strip():
        raise ValueError("release must be non-empty.")
    if not source_url.strip():
        raise ValueError("source_url must be non-empty.")

    handle, close_handle = _open_text(source)
    graph = BioKnowledgeGraph()
    counts = {"rows": 0, "genes": 0, "transcripts": 0, "proteins": 0, "gt": 0, "tp": 0}
    skipped_gene = skipped_transcript = 0
    mapping_pairs: set[tuple[str, str]] = set()
    genes_with_ncbi: set[str] = set()
    seen_gt: set[tuple[str, str]] = set()
    seen_tp: set[tuple[str, str]] = set()
    try:
        reader = csv.reader(handle, delimiter="\t")
        header = next((r for r in reader if r and any(x.strip() for x in r)), None)
        if header is None:
            raise ValueError("Ensembl BioMart input is empty.")
        normalized = {re.sub(r"[^a-z0-9]", "", h.strip().lower()): h for h in header}
        columns = {}
        for alias, canonical in _ALIASES.items():
            if alias in normalized:
                columns[canonical] = normalized[alias]
        if "gene_id" not in columns:
            raise ValueError("Ensembl BioMart input must include Gene stable ID.")

        for values in reader:
            if not values or not any(v.strip() for v in values):
                continue
            counts["rows"] += 1
            padded = values + [""] * max(0, len(header) - len(values))
            raw = {h: padded[i].strip() for i, h in enumerate(header)}
            row = {key: raw.get(col, "") for key, col in columns.items()}
            gene = row.get("gene_id", "")
            if not gene or gene == "-":
                skipped_gene += 1
                continue
            gene_eid = f"gene:Ensembl:{gene}"
            ncbi_ids = _split_ids(row.get("ncbi_gene_id", ""))
            gene_ids = {ExternalIdentifier("Ensembl Gene", gene)}
            gene_ids.update(ExternalIdentifier("NCBI Gene", x) for x in ncbi_ids)
            attrs = {k: row[k] for k in ("gene_biotype", "chromosome", "gene_start", "gene_end", "strand")
                     if row.get(k) and row[k] != "-"}
            if gene_eid not in graph.entities:
                graph.add_entity(BioEntity(
                    gene_eid, BioEntityType.GENE,
                    tuple(sorted(gene_ids, key=lambda x: (x.namespace, x.value))),
                    row.get("gene_name") or None, attributes=attrs,
                ))
                counts["genes"] += 1
            else:
                old = graph.entities[gene_eid]
                graph.entities[gene_eid] = BioEntity(
                    old.entity_id, old.entity_type,
                    tuple(sorted(set(old.identifiers) | gene_ids, key=lambda x: (x.namespace, x.value))),
                    old.preferred_name or row.get("gene_name") or None,
                    old.synonyms, {**attrs, **old.attributes},
                )
            for ncbi in ncbi_ids:
                mapping_pairs.add((gene, ncbi))
                genes_with_ncbi.add(gene)

            transcript = row.get("transcript_id", "")
            if not transcript or transcript == "-":
                skipped_transcript += 1
                continue
            transcript_eid = f"transcript:Ensembl:{transcript}"
            transcript_ids = {ExternalIdentifier("Ensembl Transcript", transcript)}
            if row.get("transcript_id_version") and row["transcript_id_version"] != "-":
                transcript_ids.add(ExternalIdentifier("Ensembl Transcript Version", row["transcript_id_version"]))
            if transcript_eid not in graph.entities:
                tattrs = {"transcript_biotype": row["transcript_biotype"]} if row.get("transcript_biotype") and row["transcript_biotype"] != "-" else {}
                graph.add_entity(BioEntity(
                    transcript_eid, BioEntityType.TRANSCRIPT,
                    tuple(sorted(transcript_ids, key=lambda x: (x.namespace, x.value))),
                    attributes=tattrs,
                ))
                counts["transcripts"] += 1
            else:
                old = graph.entities[transcript_eid]
                graph.entities[transcript_eid] = BioEntity(
                    old.entity_id, old.entity_type,
                    tuple(sorted(set(old.identifiers) | transcript_ids, key=lambda x: (x.namespace, x.value))),
                    old.preferred_name, old.synonyms, old.attributes,
                )

            evidence = EvidenceReference(
                source_database="Ensembl BioMart", source_record_id=_row_key(raw),
                source_url=source_url, release=release, retrieved_at=retrieved_at,
                assertion="Imported from an Ensembl BioMart export row.",
            )
            gt = (gene_eid, transcript_eid)
            if gt not in seen_gt:
                graph.add_relation(BioRelation(
                    _relation_id("gene_transcript", *gt), BioRelationType.GENE_TRANSCRIPT,
                    gt[0], gt[1], (evidence,),
                ))
                seen_gt.add(gt)
                counts["gt"] += 1

            protein = row.get("protein_id", "")
            if protein and protein != "-":
                protein_eid = f"protein:Ensembl:{protein}"
                protein_ids = {ExternalIdentifier("Ensembl Protein", protein)}
                if row.get("protein_id_version") and row["protein_id_version"] != "-":
                    protein_ids.add(ExternalIdentifier("Ensembl Protein Version", row["protein_id_version"]))
                if protein_eid not in graph.entities:
                    graph.add_entity(BioEntity(
                        protein_eid, BioEntityType.PROTEIN,
                        tuple(sorted(protein_ids, key=lambda x: (x.namespace, x.value))),
                    ))
                    counts["proteins"] += 1
                tp = (transcript_eid, protein_eid)
                if tp not in seen_tp:
                    graph.add_relation(BioRelation(
                        _relation_id("transcript_protein", *tp), BioRelationType.TRANSCRIPT_PROTEIN,
                        tp[0], tp[1], (evidence,),
                    ))
                    seen_tp.add(tp)
                    counts["tp"] += 1
    finally:
        if close_handle:
            handle.close()

    report = EnsemblIngestionReport(
        rows_read=counts["rows"], genes_added=counts["genes"],
        transcripts_added=counts["transcripts"], proteins_added=counts["proteins"],
        gene_transcript_edges_added=counts["gt"], transcript_protein_edges_added=counts["tp"],
        ncbi_gene_mapping_pairs=len(mapping_pairs),
        genes_without_ncbi_gene_id=counts["genes"] - len(genes_with_ncbi),
        rows_without_gene_id=skipped_gene, rows_without_transcript_id=skipped_transcript,
    )
    return graph, report
