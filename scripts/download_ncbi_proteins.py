from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
USER_AGENT = "GenomeGPT-Protein-Downloader/1.0"


def read_accessions(
    accessions: list[str] | None,
    accession_file: Path | None,
) -> list[str]:
    values: list[str] = []
    if accessions:
        values.extend(accessions)
    if accession_file:
        if not accession_file.exists():
            raise FileNotFoundError(accession_file)
        values.extend(
            line.strip()
            for line in accession_file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        )
    unique = list(dict.fromkeys(value.strip() for value in values if value.strip()))
    if not unique:
        raise ValueError("Provide at least one NCBI protein accession.")
    return unique


def fetch_fasta(
    accessions: list[str],
    email: str | None,
    timeout: int,
) -> str:
    params = {
        "db": "protein",
        "id": ",".join(accessions),
        "rettype": "fasta",
        "retmode": "text",
    }
    if email:
        params["email"] = email
    request = urllib.request.Request(
        EFETCH_URL + "?" + urllib.parse.urlencode(params),
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        fasta = response.read().decode("ascii", errors="replace")
    if not fasta.lstrip().startswith(">"):
        raise RuntimeError(
            f"NCBI returned no FASTA records for accession batch beginning "
            f"{accessions[0]}."
        )
    return fasta


def download_proteins(
    accessions: list[str],
    output_path: Path,
    manifest_path: Path,
    email: str | None = None,
    timeout: int = 180,
    batch_size: int = 100,
    delay_seconds: float = 0.34,
) -> dict:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    if delay_seconds < 0:
        raise ValueError("delay must be non-negative")
    if output_path.resolve() == manifest_path.resolve():
        raise ValueError("FASTA output and manifest paths must be different.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = output_path.with_name(output_path.name + ".part")
    record_count = 0
    try:
        with part_path.open("w", encoding="ascii", newline="\n") as output:
            for start in range(0, len(accessions), batch_size):
                batch = accessions[start:start + batch_size]
                print(
                    f"Downloading protein batch {start // batch_size + 1}: "
                    f"{len(batch)} accession(s)"
                )
                fasta = fetch_fasta(batch, email=email, timeout=timeout)
                output.write(fasta.rstrip() + "\n")
                record_count += sum(
                    1 for line in fasta.splitlines() if line.startswith(">")
                )
                if start + batch_size < len(accessions):
                    time.sleep(delay_seconds)

        if record_count == 0:
            raise RuntimeError("NCBI returned no protein FASTA records.")

        digest = hashlib.sha256()
        with part_path.open("rb") as downloaded:
            for block in iter(lambda: downloaded.read(1024 * 1024), b""):
                digest.update(block)
        part_path.replace(output_path)

        manifest = {
            "source": "NCBI Protein eFetch",
            "source_url": EFETCH_URL,
            "database": "protein",
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "requested_accessions": accessions,
            "output": str(output_path),
            "record_count": record_count,
            "sha256": digest.hexdigest(),
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return manifest
    finally:
        if part_path.exists():
            part_path.unlink()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download NCBI protein FASTA by accession using E-utilities."
    )
    parser.add_argument(
        "--accession",
        "--accessions",
        nargs="+",
        dest="accessions",
        help="One or more NCBI protein accessions (e.g. NP_000537.3).",
    )
    parser.add_argument(
        "--accession-file",
        type=Path,
        help="Text file containing one protein accession per line.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/ncbi/protein/proteins.fasta"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/raw/ncbi/protein/proteins_manifest.json"),
    )
    parser.add_argument("--email")
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--delay", type=float, default=0.34)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    accessions = read_accessions(args.accessions, args.accession_file)
    manifest = download_proteins(
        accessions=accessions,
        output_path=args.output,
        manifest_path=args.manifest,
        email=args.email,
        timeout=args.timeout,
        batch_size=args.batch_size,
        delay_seconds=args.delay,
    )
    print(
        f"Downloaded {manifest['record_count']} protein record(s) "
        f"to {args.output}"
    )
    print(f"Manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
