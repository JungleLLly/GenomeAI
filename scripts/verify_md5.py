#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Verify downloaded PubMed Baseline .xml.gz files against NCBI .md5 files.

Windows 11 / Python 3.13
Default data root:
E:\\genomeGPT\\genomeData\\ncbi2026Base

Usage:
  py verify_md5.py
  py verify_md5.py --download-missing-md5
  py verify_md5.py --file pubmed26n0001.xml.gz
"""
from __future__ import annotations

import argparse
import hashlib
import re
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_ROOT = Path(r"E:\genomeGPT\genomeData\ncbi2026Base")
BASELINE_URL = "https://ftp.ncbi.nlm.nih.gov/pubmed/baseline/"
USER_AGENT = "GenomeGPT-PubMed-MD5-Checker/1.0"


def md5_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def obtain_expected_md5(md5_path: Path, xml_name: str, timeout: int = 60) -> str:
    if not md5_path.exists():
        url = BASELINE_URL + xml_name + ".md5"
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            content = response.read().decode("ascii", errors="replace")
        md5_path.write_text(content, encoding="ascii")
    else:
        content = md5_path.read_text(encoding="ascii", errors="replace")

    # NCBI sidecar formats commonly contain a 32-hex digest, optionally followed by filename.
    match = re.search(r"\b([0-9a-fA-F]{32})\b", content)
    if not match:
        raise ValueError(f"Cannot parse MD5 digest from {md5_path}")
    return match.group(1).lower()


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify PubMed Baseline MD5 checksums.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--file", help="Verify one XML.gz filename; default verifies all matching files.")
    parser.add_argument("--download-missing-md5", action="store_true", help="Download missing NCBI .md5 sidecars.")
    args = parser.parse_args()

    if not args.root.exists():
        parser.error(f"Directory does not exist: {args.root}")

    files = [args.root / args.file] if args.file else sorted(args.root.glob("pubmed*n????.xml.gz"))
    if not files:
        print("No PubMed XML.gz files found.")
        return 2

    ok = bad = missing = 0
    for xml_path in files:
        if not xml_path.exists():
            print(f"MISSING XML: {xml_path.name}")
            missing += 1
            continue
        md5_path = xml_path.with_name(xml_path.name + ".md5")
        try:
            if not md5_path.exists() and not args.download_missing_md5:
                print(f"MISSING MD5: {md5_path.name} (use --download-missing-md5)")
                missing += 1
                continue
            expected = obtain_expected_md5(md5_path, xml_path.name)
            actual = md5_file(xml_path)
            if actual == expected:
                print(f"OK      {xml_path.name}  {actual}")
                ok += 1
            else:
                print(f"MISMATCH {xml_path.name}\n  expected: {expected}\n  actual:   {actual}")
                bad += 1
        except (OSError, urllib.error.URLError, ValueError) as exc:
            print(f"ERROR   {xml_path.name}: {exc}")
            bad += 1

    print(f"\nSummary: OK={ok}, BAD={bad}, MISSING={missing}, TOTAL={len(files)}")
    return 0 if bad == 0 and missing == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
