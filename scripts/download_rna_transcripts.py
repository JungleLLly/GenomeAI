from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path


EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
USER_AGENT = "GenomeGPT-RNA-Downloader/1.0"


def read_accessions(accessions: list[str] | None, accession_file: Path | None) -> list[str]:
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
        raise ValueError("Provide at least one RNA transcript accession.")
    return unique


def fetch_fasta(accessions: list[str], email: str | None, timeout: int) -> str:
    params = {
        "db": "nuccore",
        "id": ",".join(accessions),
        "rettype": "fasta",
        "retmode": "text",
    }
    if email:
        params["email"] = email
    url = EFETCH_URL + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", errors="replace")


def download_accessions(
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

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    fasta_parts: list[str] = []
    for start in range(0, len(accessions), batch_size):
        batch = accessions[start:start + batch_size]
        print(f"Downloading {len(batch)} transcript(s): {batch[0]} ...")
        fasta_parts.append(fetch_fasta(batch, email=email, timeout=timeout))
        if start + batch_size < len(accessions):
            time.sleep(delay_seconds)

    fasta_text = "".join(
        part.rstrip() + "\n"
        for part in fasta_parts
        if part.strip()
    )
    if not fasta_text.startswith(">"):
        raise RuntimeError("NCBI returned no FASTA records.")

    output_path.write_text(fasta_text, encoding="ascii")
    digest = hashlib.sha256(fasta_text.encode("ascii")).hexdigest()
    manifest = {
        "source": "NCBI Nucleotide eFetch",
        "database": "nuccore",
        "requested_accessions": accessions,
        "output": str(output_path),
        "record_count": fasta_text.count("\n>") + (1 if fasta_text.startswith(">") else 0),
        "sha256": digest,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download NCBI RNA transcript sequences for GenomeGPT V2 RNA preparation."
    )
    parser.add_argument(
        "--accession",
        "--accessions",
        nargs="+",
        dest="accessions",
        help="One or more RefSeq/GenBank transcript accession IDs.",
    )
    parser.add_argument(
        "--accession-file",
        type=Path,
        help="Text file containing one accession per line.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/ncbi/rna/transcripts.fasta"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/raw/ncbi/rna/transcripts_manifest.json"),
    )
    parser.add_argument("--email", default=None)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--delay", type=float, default=0.34)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    accessions = read_accessions(args.accessions, args.accession_file)
    manifest = download_accessions(
        accessions=accessions,
        output_path=args.output,
        manifest_path=args.manifest,
        email=args.email,
        timeout=args.timeout,
        batch_size=args.batch_size,
        delay_seconds=args.delay,
    )
    print(
        f"Downloaded {manifest['record_count']} transcript record(s) "
        f"to {args.output}"
    )
    print(f"Manifest: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
