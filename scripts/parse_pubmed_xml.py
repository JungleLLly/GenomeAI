#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Stream-parse PubMed Baseline .xml.gz files into JSONL.

Windows 11 / Python 3.13
Default input/output root:
E:\\genomeGPT\\genomeData\\ncbi2026Base

Install:
  py -3.13 -m pip install lxml

Usage:
  py parse_pubmed_xml.py
  py parse_pubmed_xml.py --input-dir E:\\genomeGPT\\genomeData\\ncbi2026Base
  py parse_pubmed_xml.py --limit 10000
  py parse_pubmed_xml.py --output E:\\genomeGPT\\genomeData\\ncbi2026Base\\processed\\pubmed.jsonl

Output: one PubMedArticle per JSON line, UTF-8.
This extracts metadata and abstracts; it does not download full-text PDFs.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterator

try:
    from lxml import etree
except ImportError:
    print("Missing dependency. Install with: py -3.13 -m pip install lxml", file=sys.stderr)
    raise


DEFAULT_ROOT = Path(r"E:\genomeGPT\genomeData\ncbi2026Base")
XML_TAG = "PubmedArticle"


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def text_content(element: Any) -> str:
    if element is None:
        return ""
    # itertext preserves text split by inline XML tags.
    return " ".join(" ".join(element.itertext()).split())


def first_text(node: Any, path: str) -> str:
    found = node.find(path)
    return text_content(found)


def extract_abstract(article: Any) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    abstract = article.find(".//Abstract")
    if abstract is None:
        return result
    for part in abstract.findall("AbstractText"):
        label = part.get("Label") or part.get("NlmCategory") or ""
        value = text_content(part)
        if value:
            result.append({"label": label, "text": value})
    return result


def extract_authors(article: Any) -> list[dict[str, str]]:
    authors: list[dict[str, str]] = []
    for author in article.findall(".//AuthorList/Author"):
        collective = first_text(author, "CollectiveName")
        if collective:
            authors.append({"collective_name": collective})
            continue
        item: dict[str, str] = {}
        for tag, key in (
            ("LastName", "last_name"),
            ("ForeName", "fore_name"),
            ("Initials", "initials"),
            ("Suffix", "suffix"),
        ):
            value = first_text(author, tag)
            if value:
                item[key] = value
        if item:
            authors.append(item)
    return authors


def extract_mesh(article: Any) -> list[dict[str, Any]]:
    headings: list[dict[str, Any]] = []
    for heading in article.findall(".//MeshHeadingList/MeshHeading"):
        descriptor = heading.find("DescriptorName")
        if descriptor is None:
            continue
        qualifiers = []
        for q in heading.findall("QualifierName"):
            qualifiers.append({
                "name": text_content(q),
                "ui": q.get("UI", ""),
                "major_topic": q.get("MajorTopicYN", "") == "Y",
            })
        headings.append({
            "descriptor": text_content(descriptor),
            "ui": descriptor.get("UI", ""),
            "major_topic": descriptor.get("MajorTopicYN", "") == "Y",
            "qualifiers": qualifiers,
        })
    return headings


def extract_keywords(article: Any) -> list[str]:
    values = []
    for keyword in article.findall(".//KeywordList/Keyword"):
        value = text_content(keyword)
        if value:
            values.append(value)
    return values


def extract_pubmed_article(root: Any) -> dict[str, Any]:
    medline = root.find("MedlineCitation")
    article = medline.find("Article") if medline is not None else None
    if article is None:
        return {}

    pmid = first_text(medline, "PMID") if medline is not None else ""
    journal = article.find("Journal")
    journal_title = first_text(journal, "Title") if journal is not None else ""
    iso_abbrev = first_text(journal, "ISOAbbreviation") if journal is not None else ""

    pub_date = {}
    date_node = journal.find("JournalIssue/PubDate") if journal is not None else None
    if date_node is not None:
        for child in date_node:
            key = local_name(child.tag)
            value = text_content(child)
            if value:
                pub_date[key] = value

    article_ids = []
    pubmed_data = root.find("PubmedData")
    if pubmed_data is not None:
        for item in pubmed_data.findall("ArticleIdList/ArticleId"):
            article_ids.append({
                "id_type": item.get("IdType", ""),
                "value": text_content(item),
            })

    languages = [text_content(x) for x in article.findall("Language") if text_content(x)]
    publication_types = [
        {"type": text_content(x), "ui": x.get("UI", "")}
        for x in article.findall("PublicationTypeList/PublicationType")
    ]

    record: dict[str, Any] = {
        "pmid": pmid,
        "title": first_text(article, "ArticleTitle"),
        "abstract": extract_abstract(article),
        "authors": extract_authors(article),
        "journal": {
            "title": journal_title,
            "iso_abbreviation": iso_abbrev,
            "issn": first_text(journal, "ISSN") if journal is not None else "",
        },
        "publication_date": pub_date,
        "languages": languages,
        "publication_types": publication_types,
        "mesh_headings": extract_mesh(medline) if medline is not None else [],
        "keywords": extract_keywords(medline) if medline is not None else [],
        "article_ids": article_ids,
        "source": "PubMed",
    }
    return record


def iter_records(xml_gz: Path) -> Iterator[dict[str, Any]]:
    """Incrementally parse one gzip XML file without loading it all into RAM."""
    with gzip.open(xml_gz, "rb") as stream:
        context = etree.iterparse(
            stream,
            events=("end",),
            tag=XML_TAG,
            recover=True,
            huge_tree=True,
        )
        for _, element in context:
            try:
                record = extract_pubmed_article(element)
                if record.get("pmid"):
                    yield record
            finally:
                element.clear()
                # Release already processed siblings to keep memory bounded.
                parent = element.getparent()
                if parent is not None:
                    while element.getprevious() is not None:
                        del parent[0]


def main() -> int:
    parser = argparse.ArgumentParser(description="Parse PubMed Baseline XML.gz into JSONL.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--pattern", default="pubmed*n????.xml.gz")
    parser.add_argument("--limit", type=int, default=0, help="Stop after N records (0 = all).")
    parser.add_argument("--append", action="store_true", help="Append to existing output instead of overwriting.")
    args = parser.parse_args()

    if not args.input_dir.exists():
        parser.error(f"Input directory does not exist: {args.input_dir}")
    files = sorted(args.input_dir.glob(args.pattern))
    if not files:
        print(f"No files matched {args.pattern!r} in {args.input_dir}", file=sys.stderr)
        return 2

    output = args.output or (args.input_dir / "processed" / "pubmed_metadata.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.append else "w"

    total = 0
    with output.open(mode, encoding="utf-8", newline="\n") as out:
        for file_index, xml_path in enumerate(files, start=1):
            print(f"[{file_index}/{len(files)}] Parsing {xml_path.name}", flush=True)
            try:
                for record in iter_records(xml_path):
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    total += 1
                    if total % 10000 == 0:
                        out.flush()
                        print(f"  records written: {total:,}", flush=True)
                    if args.limit and total >= args.limit:
                        print(f"Reached --limit {args.limit:,}")
                        print(f"Output: {output}")
                        return 0
            except (OSError, EOFError, etree.XMLSyntaxError) as exc:
                print(f"ERROR parsing {xml_path.name}: {exc}", file=sys.stderr)
                return 1

    print(f"\nDone. Records written: {total:,}")
    print(f"Output: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
