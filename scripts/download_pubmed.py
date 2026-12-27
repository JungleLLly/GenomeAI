#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Download NCBI PubMed Baseline XML files and their MD5 manifests.

Windows 11 / Python 3.13
Default data root:
E:\\genomeGPT\\genomeData\\ncbi2026Base

Usage:
  py download_pubmed.py
  py download_pubmed.py --year 2026 --workers 4
  py download_pubmed.py --start 1 --end 20
  py download_pubmed.py --include-md5
  py download_pubmed.py --check-only

The script discovers filenames from the official NCBI directory listing instead
of assuming that a particular year's volume count is fixed.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Iterable

DEFAULT_ROOT = Path(r"E:\genomeGPT\genomeData\ncbi2026Base")
DEFAULT_YEAR = 2026
BASELINE_URL = "https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/"
USER_AGENT = "GenomeGPT-PubMed-Downloader/1.0 (respectful bulk download)"


def fetch_text(url: str, timeout: int = 60) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        charset = response.headers.get_content_charset() or "utf-8"
        return response.read().decode(charset, errors="replace")


def discover_files(year: int) -> list[str]:
    """
    Discover PubMed Baseline XML.gz files from NCBI.

    Example:
        year = 2026
        filename prefix = pubmed26n
    """
    html = fetch_text(BASELINE_URL)

    # NCBI uses two-digit year in filenames:
    # 2026 -> pubmed26n0001.xml.gz
    year_suffix = str(year)[-2:]

    pattern = re.compile(
        rf"pubmed{year_suffix}n\d{{4}}\.xml\.gz",
        re.I
    )

    names = sorted(set(pattern.findall(html)))

    if not names:
        raise RuntimeError(
            f"No PubMed {year} Baseline files found.\n"
            f"URL: {BASELINE_URL}\n"
            f"Expected prefix: pubmed{year_suffix}n"
        )

    print(f"Discovered {len(names)} files from NCBI.")

    return names


def download_one(url: str, destination: Path, retries: int = 5, timeout: int = 180) -> tuple[str, bool, str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        return destination.name, False, "already exists"

    part = destination.with_name(destination.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            headers = {"User-Agent": USER_AGENT}
            existing = part.stat().st_size if part.exists() else 0
            if existing:
                headers["Range"] = f"bytes={existing}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as response:
                # If server ignored Range, restart rather than append duplicate bytes.
                status = getattr(response, "status", 200)
                mode = "ab" if existing and status == 206 else "wb"
                if existing and status != 206:
                    existing = 0
                with open(part, mode) as out:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
            if not part.exists() or part.stat().st_size == 0:
                raise IOError("Downloaded file is empty")
            part.replace(destination)
            return destination.name, True, "downloaded"
        except (OSError, urllib.error.URLError, TimeoutError) as exc:
            if attempt == retries:
                return destination.name, False, f"FAILED after {retries} attempts: {exc}"
            time.sleep(min(2 ** attempt, 30))
    return destination.name, False, "unknown failure"


def write_manifest(names: Iterable[str], path: Path) -> None:
    path.write_text("".join(name + "\n" for name in names), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download NCBI PubMed Baseline XML.gz files.")
    parser.add_argument("--year", type=int, default=DEFAULT_YEAR)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--workers", type=int, default=2, help="Concurrent files (default: 2; be considerate to NCBI).")
    parser.add_argument("--start", type=int, default=None, help="First volume number, e.g. 1.")
    parser.add_argument("--end", type=int, default=None, help="Last volume number, e.g. 20.")
    parser.add_argument("--include-md5", action="store_true", help="Also download each .xml.gz.md5 file.")
    parser.add_argument("--check-only", action="store_true", help="Only discover files and write manifest; do not download.")
    args = parser.parse_args()

    if args.workers < 1 or args.workers > 8:
        parser.error("--workers must be between 1 and 8")

    args.root.mkdir(parents=True, exist_ok=True)
    names = discover_files(args.year)

    def volume_number(filename: str) -> int:
        return int(re.search(r"n(\d{4})", filename).group(1))  # type: ignore[union-attr]

    if args.start is not None:
        names = [n for n in names if volume_number(n) >= args.start]
    if args.end is not None:
        names = [n for n in names if volume_number(n) <= args.end]
    if not names:
        print("No files selected.", file=sys.stderr)
        return 2

    manifest = args.root / f"pubmed{args.year}_baseline_manifest.txt"
    write_manifest(names, manifest)
    print(f"NCBI files discovered: {len(names)}")
    print(f"Manifest: {manifest}")
    print(f"Destination: {args.root}")

    if args.check_only:
        return 0

    tasks: list[tuple[str, Path]] = []
    for name in names:
        tasks.append((BASELINE_URL + name, args.root / name))
        if args.include_md5:
            md5_name = name + ".md5"
            tasks.append((BASELINE_URL + md5_name, args.root / md5_name))

    failures: list[str] = []
    completed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {
            pool.submit(download_one, url, dest): dest.name
            for url, dest in tasks
        }
        for future in concurrent.futures.as_completed(future_map):
            filename, downloaded, message = future.result()
            completed += 1
            print(f"[{completed}/{len(tasks)}] {filename}: {message}")
            if message.startswith("FAILED"):
                failures.append(filename)

    print(f"\nFinished. New downloads: {sum(1 for _ in tasks) - len(failures)} (includes files already present).")
    if failures:
        print("Failed files:")
        for name in failures:
            print("  ", name)
        print("Re-run the same command to retry; completed files are skipped.")
        return 1
    print("All requested files are present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
