"""Download a reference assembly using the official NCBI Datasets CLI."""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--accession", default="GCF_000001405.40")
    parser.add_argument("--output", default="data/raw/ncbi")
    parser.add_argument(
        "--include",
        default="genome,gff3,rna,protein",
        help="NCBI Datasets include selectors",
    )
    args = parser.parse_args()

    cli = shutil.which("datasets")
    if cli is None:
        raise SystemExit(
            "NCBI Datasets CLI was not found. Install it using the official NCBI "
            "Datasets documentation, then reopen PowerShell."
        )

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / f"{args.accession}.zip"

    command = [
        cli, "download", "genome", "accession", args.accession,
        "--include", args.include,
        "--filename", str(zip_path),
    ]
    print("Running:", " ".join(command))
    subprocess.run(command, check=True)

    print(f"Downloaded package: {zip_path}")
    print("Next: inspect package contents and verify metadata/checksums before use.")
    print("Do not assume all files in the package share the same coordinate convention.")


if __name__ == "__main__":
    main()
