from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


# GenomeAI V3 human multimodal-fusion reference data.
# GENCODE v50 is aligned to GRCh38; NCBI Gene files provide GeneID cross-links.
GENCODE_BASE = (
    "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_50/"
)
NCBI_GENE_BASE = "https://ftp.ncbi.nlm.nih.gov/gene/DATA/"

DEFAULT_ROOT = Path(r"E:\GenomeAIData")
MANIFEST_RELATIVE = Path("00_manifest/checksums/sha256_manifest.csv")
SOURCE_MANIFEST_RELATIVE = Path("00_manifest/source_versions/genome_fusion_sources.json")

# name, URL, relative destination, source label
DATASETS: dict[str, tuple[str, str, str]] = {
    # GENCODE v50 / GRCh38
    "gencode_genome": (
        GENCODE_BASE + "GRCh38.primary_assembly.genome.fa.gz",
        "01_genome/GENCODE_v50_GRCh38/GRCh38.primary_assembly.genome.fa.gz",
        "GENCODE human release 50; GRCh38 primary assembly",
    ),
    "gencode_gtf": (
        GENCODE_BASE + "gencode.v50.primary_assembly.annotation.gtf.gz",
        "01_genome/GENCODE_v50_GRCh38/gencode.v50.primary_assembly.annotation.gtf.gz",
        "GENCODE human release 50; GRCh38 primary assembly annotation",
    ),
    "gencode_transcripts": (
        GENCODE_BASE + "gencode.v50.pc_transcripts.fa.gz",
        "02_rna/GENCODE_v50/gencode.v50.pc_transcripts.fa.gz",
        "GENCODE human release 50; protein-coding transcript sequences",
    ),
    "gencode_proteins": (
        GENCODE_BASE + "gencode.v50.pc_translations.fa.gz",
        "03_protein/GENCODE_v50/gencode.v50.pc_translations.fa.gz",
        "GENCODE human release 50; protein-coding translations",
    ),
    "gencode_entrez": (
        GENCODE_BASE + "gencode.v50.metadata.EntrezGene.gz",
        "04_gene_mapping/gencode.v50.metadata.EntrezGene.gz",
        "GENCODE human release 50; transcript-to-Entrez Gene cross-reference",
    ),
    "gencode_refseq": (
        GENCODE_BASE + "gencode.v50.metadata.RefSeq.gz",
        "04_gene_mapping/gencode.v50.metadata.RefSeq.gz",
        "GENCODE human release 50; RefSeq cross-reference",
    ),
    "gencode_swissprot": (
        GENCODE_BASE + "gencode.v50.metadata.SwissProt.gz",
        "04_gene_mapping/gencode.v50.metadata.SwissProt.gz",
        "GENCODE human release 50; UniProtKB/Swiss-Prot cross-reference",
    ),

    # NCBI Gene FTP DATA. These are organism-wide mapping tables; filter TaxID=9606
    # during preprocessing rather than downloading unofficial human-only mirrors.
    "gene2accession": (
        NCBI_GENE_BASE + "gene2accession.gz",
        "04_gene_mapping/gene2accession.gz",
        "NCBI Gene FTP DATA; GeneID-to-accession mapping",
    ),
    "gene2refseq": (
        NCBI_GENE_BASE + "gene2refseq.gz",
        "04_gene_mapping/gene2refseq.gz",
        "NCBI Gene FTP DATA; GeneID-to-RefSeq mapping",
    ),
    "gene2pubmed": (
        NCBI_GENE_BASE + "gene2pubmed.gz",
        "04_gene_mapping/gene2pubmed.gz",
        "NCBI Gene FTP DATA; GeneID-to-PubMed mapping",
    ),
    "gene2ensembl": (
        NCBI_GENE_BASE + "gene2ensembl.gz",
        "04_gene_mapping/gene2ensembl.gz",
        "NCBI Gene FTP DATA; NCBI Gene-to-Ensembl mapping",
    ),
    "gene2go": (
        NCBI_GENE_BASE + "gene2go.gz",
        "04_gene_mapping/gene2go.gz",
        "NCBI Gene FTP DATA; GeneID-to-GO mapping",
    ),
    "gene_info": (
        NCBI_GENE_BASE + "gene_info.gz",
        "04_gene_mapping/gene_info.gz",
        "NCBI Gene FTP DATA; gene nomenclature and taxonomy",
    ),
    "gene_summary": (
        NCBI_GENE_BASE + "gene_summary.gz",
        "04_gene_mapping/gene_summary.gz",
        "NCBI Gene FTP DATA; NCBI gene summaries",
    ),
    "gene_refseq_uniprotkb_collab": (
        NCBI_GENE_BASE + "gene_refseq_uniprotkb_collab.gz",
        "04_gene_mapping/gene_refseq_uniprotkb_collab.gz",
        "NCBI Gene FTP DATA; RefSeq protein-to-UniProtKB mapping",
    ),
    "gene_orthologs": (
        NCBI_GENE_BASE + "gene_orthologs.gz",
        "04_gene_mapping/gene_orthologs.gz",
        "NCBI Gene FTP DATA; orthology relationships",
    ),
}

GROUPS = {
    "gencode": [
        "gencode_genome", "gencode_gtf", "gencode_transcripts",
        "gencode_proteins", "gencode_entrez", "gencode_refseq",
        "gencode_swissprot",
    ],
    "ncbi_gene": [
        "gene2accession", "gene2refseq", "gene2pubmed", "gene2ensembl",
        "gene2go", "gene_info", "gene_summary",
        "gene_refseq_uniprotkb_collab", "gene_orthologs",
    ],
    "all": list(DATASETS),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest().upper()


def gzip_test(path: Path) -> None:
    """Read the complete gzip stream so truncation and CRC errors are detected."""
    with gzip.open(path, "rb") as handle:
        while handle.read(8 * 1024 * 1024):
            pass


def remote_size(url: str, timeout: int) -> int | None:
    request = urllib.request.Request(
        url,
        method="HEAD",
        headers={"User-Agent": "GenomeAI-data-downloader/1.0"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            value = response.headers.get("Content-Length")
            return int(value) if value and value.isdigit() else None
    except Exception:
        # Some FTP/HTTP front ends reject HEAD. Try a one-byte ranged GET.
        request = urllib.request.Request(
            url,
            headers={
                "Range": "bytes=0-0",
                "User-Agent": "GenomeAI-data-downloader/1.0",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                content_range = response.headers.get("Content-Range", "")
                match = re.search(r"/(\d+)$", content_range)
                if match:
                    return int(match.group(1))
                value = response.headers.get("Content-Length")
                return int(value) if value and value.isdigit() else None
        except Exception:
            return None


def move_aside(path: Path, label: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = path.with_name(f"{path.name}.{label}_{stamp}")
    path.replace(backup)
    print(f"[PRESERVED] moved aside: {backup}")
    return backup


def download_resumable(
    url: str,
    destination: Path,
    expected_size: int | None,
    retries: int,
    timeout: int,
    chunk_size: int,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")

    for attempt in range(1, retries + 1):
        try:
            offset = partial.stat().st_size if partial.exists() else 0

            if expected_size is not None and offset > expected_size:
                move_aside(partial, "oversized_part")
                offset = 0

            headers = {"User-Agent": "GenomeAI-data-downloader/1.0"}
            if offset:
                headers["Range"] = f"bytes={offset}-"

            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = getattr(response, "status", 200)

                if offset:
                    content_range = response.headers.get("Content-Range", "")
                    valid_range = (
                        status == 206
                        and content_range.startswith(f"bytes {offset}-")
                    )
                    if valid_range:
                        mode = "ab"
                    else:
                        # Server ignored or mishandled Range: restart safely.
                        mode = "wb"
                        offset = 0
                else:
                    if status not in (200, 206):
                        raise RuntimeError(f"Unexpected HTTP status {status}")
                    mode = "wb"

                with partial.open(mode) as output:
                    while True:
                        block = response.read(chunk_size)
                        if not block:
                            break
                        output.write(block)
                    output.flush()
                    os.fsync(output.fileno())

            actual_size = partial.stat().st_size
            if actual_size == 0:
                raise RuntimeError("Downloaded file is empty")
            if expected_size is not None and actual_size != expected_size:
                raise RuntimeError(
                    f"Size mismatch: downloaded {actual_size:,}, "
                    f"remote {expected_size:,} bytes"
                )

            # Verify gzip before promoting .part to the final filename.
            gzip_test(partial)
            partial.replace(destination)
            print(f"[DOWNLOADED] {destination.name} ({actual_size:,} bytes)")
            return

        except Exception as exc:
            print(f"[RETRY {attempt}/{retries}] {destination.name}: {exc}")
            if attempt == retries:
                raise
            time.sleep(min(2 ** attempt, 60))


def load_csv_manifest(path: Path) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            filename = row.get("File", "")
            if filename:
                rows[filename] = row
    return rows


def write_csv_manifest(path: Path, rows: dict[str, dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["File", "Size", "SHA256"])
        writer.writeheader()
        for filename in sorted(rows):
            writer.writerow(rows[filename])
    temp.replace(path)


def validate_existing(
    destination: Path,
    expected_size: int | None,
    timeout: int,
) -> bool:
    if not destination.exists():
        return False

    size = destination.stat().st_size
    if expected_size is not None and size != expected_size:
        print(
            f"[INVALID SIZE] {destination.name}: local={size:,}, "
            f"remote={expected_size:,}"
        )
        return False

    try:
        gzip_test(destination)
        print(f"[VALID GZIP] {destination.name} ({size:,} bytes)")
        return True
    except Exception as exc:
        print(f"[INVALID GZIP] {destination.name}: {exc}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Download and validate GenomeAI V3 human multimodal fusion data "
            "(GENCODE v50 / GRCh38 + NCBI Gene mappings)."
        )
    )
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--include",
        nargs="+",
        choices=["all", "gencode", "ncbi_gene", *DATASETS.keys()],
        default=["all"],
        help="Dataset groups or individual dataset keys.",
    )
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--chunk-mb", type=int, default=4)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Redownload selected files; existing files are preserved as backups.",
    )
    parser.add_argument(
        "--no-remote-size-check",
        action="store_true",
        help="Skip remote Content-Length probing (not recommended).",
    )
    args = parser.parse_args()

    if args.retries < 1 or args.timeout < 1 or args.chunk_mb < 1:
        parser.error("--retries, --timeout and --chunk-mb must be positive")

    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    selected: list[str] = []
    for item in args.include:
        keys = GROUPS[item] if item in GROUPS else [item]
        for key in keys:
            if key not in selected:
                selected.append(key)

    manifest_path = root / MANIFEST_RELATIVE
    manifest_rows = load_csv_manifest(manifest_path)
    source_records: dict[str, dict[str, object]] = {}

    print(f"GenomeAI data root: {root}")
    print(f"Selected datasets: {len(selected)}")
    print("Human reference: TaxID 9606 | GENCODE v50 | GRCh38")

    for key in selected:
        url, relative_path, source = DATASETS[key]
        destination = root / Path(relative_path)
        print(f"\n===== {key} =====")
        print(f"URL: {url}")
        print(f"Target: {destination}")

        expected_size = None
        if not args.no_remote_size_check:
            expected_size = remote_size(url, args.timeout)
            if expected_size is None:
                print("[WARN] Remote size unavailable; gzip integrity will be checked.")
            else:
                print(f"[REMOTE SIZE] {expected_size:,} bytes")

        if args.force and destination.exists():
            move_aside(destination, "pre_force_backup")

        valid = validate_existing(destination, expected_size, args.timeout)
        if not valid:
            if destination.exists():
                move_aside(destination, "invalid_backup")
            download_resumable(
                url=url,
                destination=destination,
                expected_size=expected_size,
                retries=args.retries,
                timeout=args.timeout,
                chunk_size=args.chunk_mb * 1024 * 1024,
            )

        final_size = destination.stat().st_size
        final_sha256 = sha256_file(destination)
        manifest_rows[str(destination)] = {
            "File": str(destination),
            "Size": str(final_size),
            "SHA256": final_sha256,
        }
        source_records[key] = {
            "file": str(destination),
            "url": url,
            "source": source,
            "size_bytes": final_size,
            "sha256": final_sha256,
            "gzip_integrity": "passed",
            "verified_at_utc": utc_now(),
            "remote_size_bytes": expected_size,
        }
        print(f"[SHA256] {final_sha256}")

        # Persist after each file so an interruption does not lose completed work.
        write_csv_manifest(manifest_path, manifest_rows)

    source_manifest_path = root / SOURCE_MANIFEST_RELATIVE
    source_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    existing_sources: dict[str, object] = {}
    if source_manifest_path.exists():
        try:
            existing_sources = json.loads(
                source_manifest_path.read_text(encoding="utf-8")
            )
        except Exception:
            existing_sources = {}

    existing_files = existing_sources.get("files", {})
    if not isinstance(existing_files, dict):
        existing_files = {}
    existing_files.update(source_records)

    source_manifest = {
        "project": "GenomeAI V3",
        "organism": "Homo sapiens",
        "tax_id": 9606,
        "genome_assembly": "GRCh38.p14",
        "gencode_release": "GENCODE human release 50",
        "generated_at_utc": utc_now(),
        "files": existing_files,
    }
    temp_json = source_manifest_path.with_name(source_manifest_path.name + ".tmp")
    temp_json.write_text(
        json.dumps(source_manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temp_json.replace(source_manifest_path)

    print("\n[COMPLETE]")
    print(f"SHA256 manifest: {manifest_path}")
    print(f"Source manifest: {source_manifest_path}")
    print("Note: SHA256 values are locally calculated integrity fingerprints.")
    print("They are not provider-published checksums unless separately documented.")


if __name__ == "__main__":
    main()
