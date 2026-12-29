from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


ASSEMBLY = "GCF_000001405.40"
ASSEMBLY_NAME = "GCF_000001405.40_GRCh38.p14"

BASE_URL = (
    "https://ftp.ncbi.nlm.nih.gov/genomes/all/"
    "GCF/000/001/405/"
    f"{ASSEMBLY_NAME}/"
)

FILES = {
    "genomic": f"{ASSEMBLY_NAME}_genomic.fna.gz",
    "gff": f"{ASSEMBLY_NAME}_genomic.gff.gz",
    "rna": f"{ASSEMBLY_NAME}_rna.fna.gz",
    "protein": f"{ASSEMBLY_NAME}_protein.faa.gz",
}


def download_file(
    url: str,
    destination: Path,
    retries: int = 5,
    timeout: int = 60,
) -> None:
    """Download a file with HTTP Range resume support."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")

    for attempt in range(1, retries + 1):
        try:
            existing_size = partial.stat().st_size if partial.exists() else 0

            headers = {
                "User-Agent": "GenomeGPT/2.1 (research data downloader)"
            }

            if existing_size:
                headers["Range"] = f"bytes={existing_size}-"

            request = urllib.request.Request(url, headers=headers)

            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = response.status

                # A server may ignore Range and return the entire file.
                if existing_size and status != 206:
                    existing_size = 0
                    mode = "wb"
                else:
                    mode = "ab" if existing_size else "wb"

                if status not in (200, 206):
                    raise RuntimeError(f"Unexpected HTTP status: {status}")

                with partial.open(mode) as output:
                    while True:
                        block = response.read(1024 * 1024)
                        if not block:
                            break
                        output.write(block)
                    output.flush()
                    os.fsync(output.fileno())

            if partial.stat().st_size == 0:
                raise RuntimeError("Downloaded file is empty")

            partial.replace(destination)
            print(f"[OK] {destination.name}: {destination.stat().st_size:,} bytes")
            return

        except Exception as exc:
            print(
                f"[WARN] Attempt {attempt}/{retries} failed: {exc}"
            )
            if attempt == retries:
                raise
            time.sleep(min(2 ** attempt, 60))


def load_md5_checksums(path: Path) -> dict[str, str]:
    checksums = {}

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            fields = line.strip().split(maxsplit=1)
            if len(fields) != 2:
                continue

            md5, filename = fields
            filename = filename.lstrip("*").removeprefix("./")
            checksums[Path(filename).name] = md5.lower()

    return checksums


def calculate_md5(path: Path) -> str:
    digest = hashlib.md5()

    with path.open("rb") as file:
        while block := file.read(8 * 1024 * 1024):
            digest.update(block)

    return digest.hexdigest()


def calculate_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        while block := file.read(8 * 1024 * 1024):
            digest.update(block)

    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download NCBI GRCh38.p14 assembly files."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(r"E:\genomeGPT\genomeData\GRCh38"),
    )
    parser.add_argument(
        "--include",
        nargs="+",
        choices=["genomic", "gff", "rna", "protein"],
        default=["genomic", "gff", "rna", "protein"],
    )
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--force", action="store_true")

    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Assembly: {ASSEMBLY_NAME}")
    print(f"Output:   {args.output_dir}")
    print(f"URL:      {BASE_URL}")

    checksum_file = args.output_dir / "md5checksums.txt"

    if not checksum_file.exists() or args.force:
        download_file(
            BASE_URL + "md5checksums.txt",
            checksum_file,
            args.retries,
            args.timeout,
        )

    checksums = load_md5_checksums(checksum_file)
    manifest = {
        "assembly": ASSEMBLY,
        "assembly_name": ASSEMBLY_NAME,
        "source": BASE_URL,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "files": {},
    }

    for category in args.include:
        filename = FILES[category]
        destination = args.output_dir / filename

        if args.force and destination.exists():
            destination.unlink()

        if not destination.exists():
            download_file(
                BASE_URL + filename,
                destination,
                args.retries,
                args.timeout,
            )
        else:
            print(f"[EXISTS] {filename}")

        actual_md5 = calculate_md5(destination)
        expected_md5 = checksums.get(filename)

        if expected_md5 is None:
            raise RuntimeError(
                f"No MD5 entry found for {filename} in NCBI manifest"
            )

        if actual_md5 != expected_md5:
            raise RuntimeError(
                f"MD5 mismatch for {filename}: "
                f"expected={expected_md5}, actual={actual_md5}"
            )

        print(f"[MD5 OK] {filename}")

        manifest["files"][category] = {
            "filename": filename,
            "size_bytes": destination.stat().st_size,
            "md5": actual_md5,
            "sha256": calculate_sha256(destination),
            "url": BASE_URL + filename,
        }

    manifest_path = args.output_dir / "download_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\n[COMPLETE] Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
