from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Iterator

ROOT_DEFAULT = Path(r"E:\GenomeAIData")
TAX_ID = "9606"
RELEASE = "GENCODE v50 / GRCh38.p14"
SPLITS = ("train", "validation", "test")
ATTR_RE = re.compile(r'(\w+)\s+"([^"]*)"')


def base_id(value: str) -> str:
    return value.split(".", 1)[0]


def parse_attributes(value: str) -> dict[str, str]:
    return dict(ATTR_RE.findall(value))


def iter_fasta(path: Path) -> Iterator[tuple[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        header = None
        chunks: list[str] = []
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks).upper()
                header, chunks = line[1:], []
            else:
                chunks.append(line)
        if header is not None:
            yield header, "".join(chunks).upper()


def normalize_rna_sequence(sequence: str) -> str:
    """Normalize nucleotide FASTA transcript notation to the RNA alphabet."""
    return sequence.upper().replace("T", "U")


def parse_split(gene_id: str) -> str:
    value = int(hashlib.sha256(gene_id.encode("utf-8")).hexdigest()[:8], 16) % 100
    return "train" if value < 80 else "validation" if value < 90 else "test"


def write_jsonl(path: Path, rows) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    count = 0
    with temp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
            count += 1
    os.replace(temp, path)
    return count


def decompress_genome(source: Path, destination: Path) -> None:
    if destination.exists() and destination.stat().st_size > 0:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(destination.suffix + ".part")
    with gzip.open(source, "rb") as src, temp.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
    temp.replace(destination)


class IndexedFasta:
    """Small in-process .fai-style reader for an uncompressed FASTA file."""
    def __init__(self, path: Path):
        self.path = path
        self.index: dict[str, tuple[int, int, int, int]] = {}
        name = None
        offset = 0
        line_bases = line_width = 0
        with path.open("rb") as handle:
            while True:
                line_offset = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if line.startswith(b">"):
                    if name is not None:
                        self.index[name] = (offset, line_bases, line_width, 0)
                    name = line[1:].decode("utf-8").strip().split()[0]
                    offset, line_bases, line_width = 0, 0, 0
                else:
                    stripped = line.rstrip(b"\r\n")
                    if name is not None and stripped:
                        if not line_bases:
                            offset, line_bases, line_width = line_offset, len(stripped), len(line)
            if name is not None:
                self.index[name] = (offset, line_bases, line_width, 0)
        if not self.index:
            raise ValueError(f"No FASTA records indexed in {path}")
        self.handle = path.open("rb")

    def fetch(self, name: str, start: int, end: int) -> str:
        if name not in self.index:
            raise KeyError(f"Reference sequence {name!r} absent from genome FASTA")
        offset, line_bases, line_width, _ = self.index[name]
        if start < 0 or end < start:
            raise ValueError("Invalid FASTA coordinates")
        parts = []
        pos = start
        while pos < end:
            line_pos = pos // line_bases
            in_line = pos % line_bases
            take = min(end - pos, line_bases - in_line)
            self.handle.seek(offset + line_pos * line_width + in_line)
            parts.append(self.handle.read(take).decode("ascii").upper())
            pos += take
        return "".join(parts)

    def close(self):
        self.handle.close()


def parse_gtf_exons(path: Path, wanted: set[str]):
    exons: dict[str, list[tuple[str, int, int, str]]] = defaultdict(list)
    gene_for_tx: dict[str, str] = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 9 or fields[2] != "exon":
                continue
            attrs = parse_attributes(fields[8])
            tx = attrs.get("transcript_id")
            gene = attrs.get("gene_id")
            if not tx or not gene:
                continue
            tx_key = base_id(tx)
            if tx_key not in wanted:
                continue
            if attrs.get("gene_type") != "protein_coding":
                continue
            # GTF 1-based inclusive -> 0-based half-open.
            exons[tx_key].append((fields[0], int(fields[3]) - 1, int(fields[4]), fields[6]))
            gene_for_tx[tx_key] = base_id(gene)
    return exons, gene_for_tx


def parse_gencode_entrez(path: Path) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            fields = line.strip().split()
            if len(fields) >= 2 and fields[1] not in {"-", ""}:
                result[base_id(fields[0])].add(fields[1])
    return result


def parse_gene2ensembl(path: Path) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 4 or fields[0] != TAX_ID:
                continue
            gene_id, ensembl_gene = fields[1], fields[2]
            if gene_id not in {"", "-"} and ensembl_gene not in {"", "-"}:
                result[base_id(ensembl_gene)].add(gene_id)
    return result


def parse_gene_summaries(path: Path) -> dict[str, str]:
    result = {}
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t", 2)
            if len(fields) == 3 and fields[0] == TAX_ID and fields[2].strip() not in {"", "-"}:
                result[fields[1]] = " ".join(fields[2].split())
    return result


def parse_gene2pubmed(path: Path) -> dict[str, list[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 3 and fields[0] == TAX_ID and fields[1] not in {"", "-"} and fields[2] not in {"", "-"}:
                result[fields[1]].add(fields[2])
    return {key: sorted(values, key=lambda item: int(item)) for key, values in result.items()}


def sequence_record(record_id: str, modality: str, entity: dict, sequence: str, split: str, source_file: str, attributes=None):
    return {
        "record_id": record_id,
        "modality": modality,
        "entity": entity,
        "sequence": sequence,
        "sequence_metadata": {
            "length": len(sequence),
            "sha256": hashlib.sha256(sequence.encode("ascii")).hexdigest(),
            "n_fraction": sequence.count("N") / len(sequence) if sequence else 0.0,
        },
        "split": split,
        "reference": {"assembly": "GRCh38.p14", "source_database": "GENCODE v50"},
        "coordinates": None,
        "provenance": {"source": "GENCODE", "source_file": source_file, "release": RELEASE},
        "attributes": attributes or {},
    }


def text_record(record_id: str, gene_id: str, gene_name: str, summary: str, pmids: list[str], split: str):
    return {
        "record_id": record_id,
        "text": summary,
        "title": f"{gene_name} (NCBI Gene {gene_id})",
        "abstract": summary,
        "source": "NCBI Gene gene_summary",
        "source_accession": gene_id,
        "split": split,
        "attributes": {"tax_id": TAX_ID, "gene_id": gene_id, "gene_name": gene_name, "pmids": pmids[:200],
                       "pmid_count": len(pmids), "pmid_source": "NCBI gene2pubmed"},
    }


def _iter_jsonl(path: Path):
    """Yield JSONL records while ensuring the underlying file is closed."""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def build(root: Path, output: Path, max_transcripts: int | None = None) -> dict:
    files = {
        "genome": root / "01_genome/GENCODE_v50_GRCh38/GRCh38.primary_assembly.genome.fa.gz",
        "gtf": root / "01_genome/GENCODE_v50_GRCh38/gencode.v50.primary_assembly.annotation.gtf.gz",
        "rna": root / "02_rna/GENCODE_v50/gencode.v50.pc_transcripts.fa.gz",
        "protein": root / "03_protein/GENCODE_v50/gencode.v50.pc_translations.fa.gz",
        "entrez": root / "04_gene_mapping/gencode.v50.metadata.EntrezGene.gz",
        "gene2ensembl": root / "04_gene_mapping/gene2ensembl.gz",
        "gene_summary": root / "04_gene_mapping/gene_summary.gz",
        "gene2pubmed": root / "04_gene_mapping/gene2pubmed.gz",
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing required raw input files:\n" + "\n".join(missing))

    print("[1/7] Loading GENCODE transcript and protein FASTA records...")
    rna: dict[str, tuple[str, str, str]] = {}
    for header, seq in iter_fasta(files["rna"]):
        fields = header.split("|")
        if len(fields) < 2:
            continue
        tx, gene = base_id(fields[0]), base_id(fields[1])
        gene_name = fields[5] if len(fields) > 5 else gene
        if tx not in rna:
            rna[tx] = (seq, gene, gene_name)
    protein: dict[str, tuple[str, str]] = {}
    for header, seq in iter_fasta(files["protein"]):
        fields = header.split("|")
        if len(fields) < 3:
            continue
        protein_id, tx, gene = base_id(fields[0]), base_id(fields[1]), base_id(fields[2])
        if tx not in protein:
            protein[tx] = (protein_id, seq)
    if max_transcripts is not None:
        allowed = set(sorted(rna)[:max_transcripts])
        rna = {key: value for key, value in rna.items() if key in allowed}
        protein = {key: value for key, value in protein.items() if key in allowed}

    print("[2/7] Resolving GTF exon coordinates and GeneID mappings...")
    exons, gtf_gene = parse_gtf_exons(files["gtf"], set(rna))
    entrez = parse_gencode_entrez(files["entrez"])
    ensembl_to_geneid = parse_gene2ensembl(files["gene2ensembl"])
    summaries = parse_gene_summaries(files["gene_summary"])
    gene_pmids = parse_gene2pubmed(files["gene2pubmed"])

    transcript_geneid: dict[str, str] = {}
    ambiguous_gene_mappings = 0
    for tx, (_, ensg, _) in rna.items():
        ids = entrez.get(tx, set())
        if not ids:
            ids = ensembl_to_geneid.get(ensg, set())
        if len(ids) == 1:
            transcript_geneid[tx] = next(iter(ids))
        elif len(ids) > 1:
            ambiguous_gene_mappings += 1

    print("[3/7] Preparing indexed GRCh38 reference (one-time decompression)...")
    work = output / "_work"
    genome_fa = work / "GRCh38.primary_assembly.genome.fa"
    decompress_genome(files["genome"], genome_fa)
    fasta = IndexedFasta(genome_fa)

    out_paths = {name: output / f"{name}.jsonl" for name in ("dna", "rna", "protein", "text")}
    handles = {name: path.with_suffix(".jsonl.tmp").open("w", encoding="utf-8", newline="\n")
               for name, path in out_paths.items()}
    pair_path = output / "alignment.jsonl"
    pair_tmp = pair_path.with_suffix(".jsonl.tmp")
    pair_handle = pair_tmp.open("w", encoding="utf-8", newline="\n")
    counts = defaultdict(int)
    mismatch_count = missing_gtf = missing_geneid = missing_summary = 0
    excluded_protein_records: list[dict[str, str | int]] = []
    split_gene_seen: dict[str, str] = {}
    dna_seen_genes: set[str] = set()
    complement = str.maketrans("ACGTN", "TGCAN")

    def emit(handle, row):
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")

    try:
        print("[4/7] Materializing gene, transcript and protein records...")
        for tx in sorted(rna):
            rna_seq, ensg, gene_name = rna[tx]
            geneid = transcript_geneid.get(tx)
            if not geneid:
                missing_geneid += 1
                continue
            if geneid not in summaries:
                missing_summary += 1
                continue
            exon_rows = exons.get(tx)
            if not exon_rows:
                missing_gtf += 1
                continue
            strands = {row[3] for row in exon_rows}
            seqnames = {row[0] for row in exon_rows}
            if len(strands) != 1 or len(seqnames) != 1:
                continue
            strand = next(iter(strands))
            chrom = next(iter(seqnames))
            ordered = sorted(exon_rows, key=lambda row: row[1], reverse=(strand == "-"))
            dna_parts = []
            for seqname, start, end, _ in ordered:
                segment = fasta.fetch(seqname, start, end)
                if strand == "-":
                    segment = segment.translate(complement)[::-1]
                dna_parts.append(segment)
            dna_seq = "".join(dna_parts)
            # GENCODE transcript FASTA stores transcript sequences with T; GenomeAI
            # uses the canonical RNA alphabet (U) in all serialized RNA records.
            rna_seq = normalize_rna_sequence(rna_seq)
            if dna_seq != rna_seq.replace("U", "T"):
                mismatch_count += 1
                continue

            split = parse_split(geneid)
            previous = split_gene_seen.setdefault(geneid, split)
            if previous != split:
                raise RuntimeError(f"GeneID {geneid} was assigned to multiple splits")
            tx_entity = f"ensembl:transcript:{tx}"
            gene_entity = f"ncbi:gene:{geneid}"
            dna_id, rna_id = f"dna:{tx}", f"rna:{tx}"
            emit(handles["dna"], sequence_record(dna_id, "dna",
                {"entity_type": "transcript", "entity_id": tx_entity, "gene_id": geneid,
                 "gene_name": gene_name, "transcript_id": tx},
                dna_seq, split, files["genome"].name, {
                    "ensembl_gene_id": ensg, "transcript_id": tx,
                    "chromosome": chrom, "strand": strand,
                    "genomic_exons_0based_halfopen": [
                        {"start": start, "end": end} for _, start, end, _ in ordered
                    ],
                }))
            emit(handles["rna"], sequence_record(rna_id, "rna",
                {"entity_type": "transcript", "entity_id": tx_entity, "gene_id": geneid,
                 "gene_name": gene_name, "transcript_id": tx},
                rna_seq, split, files["rna"].name, {"ensembl_gene_id": ensg, "transcript_id": tx}))
            counts["dna"] += 1
            counts["rna"] += 1

            evidence_gtf = {"source_database": "GENCODE v50 GTF", "source_record_id": tx,
                            "source_url": "https://www.gencodegenes.org/human/release_50.html",
                            "release": RELEASE, "assertion": "GTF exon coordinates reconstruct the exact GENCODE transcript sequence"}
            emit(pair_handle, {"example_id": hashlib.sha256(f"dna-rna|{tx}|{split}".encode()).hexdigest(),
                "split": split, "pair": {"source_record_id": dna_id, "source_modality": "dna",
                "target_record_id": rna_id, "target_modality": "rna", "relation_id": f"gene-transcript:{tx}",
                "relation_type": "genomic_exon_sequence_to_transcript", "evidence": [evidence_gtf],
                "qualifiers": {"sequence_identity": 1.0, "gene_id": geneid}, "split": split}})
            counts["dna_rna_pairs"] += 1

            if tx in protein:
                protein_id, protein_seq = protein[tx]
                if "*" in protein_seq:
                    counts["protein_records_excluded_contains_stop_symbol"] += 1
                    excluded_protein_records.append({
                        "protein_id": protein_id,
                        "transcript_id": tx,
                        "gene_id": geneid,
                        "reason": "contains_stop_symbol",
                        "stop_symbol_count": protein_seq.count("*"),
                    })
                else:
                    p_record_id = f"protein:{protein_id}:{tx}"
                    emit(handles["protein"], sequence_record(p_record_id, "protein",
                        {"entity_type": "protein", "entity_id": f"ensembl:protein:{protein_id}",
                         "gene_id": geneid, "gene_name": gene_name, "transcript_id": tx,
                         "protein_id": protein_id},
                        protein_seq, split, files["protein"].name,
                        {"ensembl_gene_id": ensg, "transcript_id": tx, "protein_id": protein_id}))
                    counts["protein"] += 1
                    evidence_protein = {"source_database": "GENCODE v50 protein FASTA", "source_record_id": protein_id,
                        "source_url": "https://www.gencodegenes.org/human/release_50.html", "release": RELEASE,
                        "assertion": "Protein FASTA header explicitly links ENSP accession to ENST transcript"}
                    emit(pair_handle, {"example_id": hashlib.sha256(f"rna-protein|{tx}|{split}".encode()).hexdigest(),
                        "split": split, "pair": {"source_record_id": rna_id, "source_modality": "rna",
                        "target_record_id": p_record_id, "target_modality": "protein",
                        "relation_id": f"transcript-protein:{tx}", "relation_type": "transcript_translation",
                        "evidence": [evidence_protein], "qualifiers": {"gene_id": geneid}, "split": split}})
                    counts["rna_protein_pairs"] += 1

            t_record_id = f"text:ncbi-gene:{geneid}"
            pmids = gene_pmids.get(geneid, [])
            if geneid not in dna_seen_genes:
                emit(handles["text"], text_record(t_record_id, geneid, gene_name,
                    summaries[geneid], pmids, split))
                dna_seen_genes.add(geneid)
                counts["text"] += 1
            evidence_text = {"source_database": "NCBI Gene gene_summary", "source_record_id": geneid,
                "source_url": "https://ftp.ncbi.nlm.nih.gov/gene/DATA/gene_summary.gz",
                "assertion": "NCBI Gene summary is keyed by the same numeric GeneID"}
            emit(pair_handle, {"example_id": hashlib.sha256(f"rna-text|{tx}|{geneid}|{split}".encode()).hexdigest(),
                "split": split, "pair": {"source_record_id": rna_id, "source_modality": "rna",
                "target_record_id": t_record_id, "target_modality": "text",
                "relation_id": f"gene-text:{geneid}", "relation_type": "gene_summary_association",
                "evidence": [evidence_text], "qualifiers": {"gene_id": geneid, "pmid_count": len(pmids)},
                "split": split}})
            counts["rna_text_pairs"] += 1

        print("[5/7] Closing and atomically promoting JSONL outputs...")
    finally:
        fasta.close()
        for handle in handles.values():
            handle.close()
        pair_handle.close()

    for name, path in out_paths.items():
        temp = path.with_suffix(".jsonl.tmp")
        temp.replace(path)
    pair_tmp.replace(pair_path)

    print("[6/7] Writing provenance and quality-control manifest...")
    report = {
        "schema_version": "1.0",
        "source": RELEASE,
        "tax_id": TAX_ID,
        "input_root": str(root),
        "output_root": str(output),
        "inputs": {name: str(path) for name, path in files.items()},
        "record_counts": {name: counts[name] for name in ("dna", "rna", "protein", "text")},
        "pair_counts": {name: counts[name] for name in ("dna_rna_pairs", "rna_protein_pairs", "rna_text_pairs")},
        "quality": {
            "exact_dna_rna_sequence_matches": counts["dna_rna_pairs"],
            "sequence_mismatches_excluded": mismatch_count,
            "transcripts_missing_gtf_exons": missing_gtf,
            "transcripts_missing_unambiguous_geneid": missing_geneid,
            "genes_missing_ncbi_summary": missing_summary,
            "ambiguous_geneid_mappings": ambiguous_gene_mappings,
            "protein_records_excluded_contains_stop_symbol": counts["protein_records_excluded_contains_stop_symbol"],
            "protein_exclusion_policy": "Protein FASTA records containing '*' are excluded from protein.jsonl and their RNA-to-protein alignment examples are not emitted; corresponding DNA, RNA and text records are retained",
            "split_policy": "deterministic SHA256 of NCBI GeneID: 80/10/10; all records for a GeneID share a split",
            "excluded_protein_records": excluded_protein_records,
            "text_policy": "NCBI Gene summaries; gene2pubmed PMIDs are provenance metadata only, not article abstracts",
        },
        "split_counts": {
            split: {
                name: sum(
                    1
                    for row in _iter_jsonl(out_paths[name])
                    if row.get("split") == split
                )
                for name in ("dna", "rna", "protein", "text")
            }
            for split in SPLITS
        },
    }
    report_path = output / "fusion_data_manifest.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[7/7] Complete:")
    print(json.dumps({"output": str(output), "record_counts": report["record_counts"],
                      "pair_counts": report["pair_counts"], "quality": report["quality"]},
                     indent=2, ensure_ascii=False))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Build high-quality GenomeAI fusion records from raw GENCODE v50 / NCBI Gene data only.")
    parser.add_argument("--root", type=Path, default=ROOT_DEFAULT)
    parser.add_argument("--output", type=Path, default=ROOT_DEFAULT / "06_fusion_training")
    parser.add_argument("--max-transcripts", type=int, default=None,
                        help="Optional smoke-test cap; omit for the full dataset.")
    args = parser.parse_args()
    if args.max_transcripts is not None and args.max_transcripts <= 0:
        parser.error("--max-transcripts must be positive")
    build(args.root, args.output, args.max_transcripts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
