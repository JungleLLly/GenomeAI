"""Fetch PubMed metadata and abstracts using NCBI E-utilities."""
from __future__ import annotations

import argparse
import json
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"


def text_of(node, path):
    found = node.find(path)
    if found is None:
        return ""
    return " ".join("".join(found.itertext()).split())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True, help="PubMed search query")
    parser.add_argument("--retmax", type=int, default=100000000)
    parser.add_argument("--output", required=True)
    parser.add_argument("--email", default=os.getenv("NCBI_EMAIL", ""))
    parser.add_argument("--tool", default="GenomeGPTResearch")
    args = parser.parse_args()

    if args.retmax < 1 or args.retmax > 100000000:
        raise ValueError("--retmax must be between 1 and 10000 for this starter script")

    common = {
        "db": "pubmed",
        "term": args.query,
        "retmax": args.retmax,
        "retmode": "json",
        "tool": args.tool,
    }
    if args.email:
        common["email"] = args.email
    api_key = os.getenv("NCBI_API_KEY")
    if api_key:
        common["api_key"] = api_key

    session = requests.Session()
    search = session.get(
        f"{BASE}/esearch.fcgi",
        params=common,
        timeout=60,
    )
    search.raise_for_status()
    id_list = search.json().get("esearchresult", {}).get("idlist", [])
    if not id_list:
        print("No PubMed records found.")
        return

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Conservative pacing. Check current NCBI E-utilities policies before large jobs.
    pause = 0.12 if api_key else 0.4
    count = 0
    with output.open("a", encoding="utf-8") as handle:
        for offset in range(0, len(id_list), 100):
            batch = id_list[offset:offset + 100]
            params = {
                "db": "pubmed",
                "id": ",".join(batch),
                "retmode": "xml",
                "tool": args.tool,
            }
            if args.email:
                params["email"] = args.email
            if api_key:
                params["api_key"] = api_key

            response = session.get(
                f"{BASE}/efetch.fcgi",
                params=params,
                timeout=90,
            )
            response.raise_for_status()
            root = ET.fromstring(response.text)

            for article in root.findall(".//PubmedArticle"):
                pmid = text_of(article, ".//PMID")
                title = text_of(article, ".//ArticleTitle")
                abstract_parts = [
                    " ".join("".join(item.itertext()).split())
                    for item in article.findall(".//Abstract/AbstractText")
                ]
                abstract = "\n".join(part for part in abstract_parts if part)

                journal = text_of(article, ".//Journal/Title")
                pub_date = text_of(article, ".//PubDate")
                doi = ""
                for aid in article.findall(".//ArticleId"):
                    if aid.attrib.get("IdType", "").lower() == "doi":
                        doi = "".join(aid.itertext()).strip()
                        break

                record = {
                    "pmid": pmid,
                    "title": title,
                    "abstract": abstract,
                    "journal": journal,
                    "publication_date": pub_date,
                    "doi": doi,
                    "source": "NCBI PubMed",
                    "source_url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "",
                    "retrieved_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "query": args.query,
                    "content_type": "metadata_and_abstract",
                }
                if title or abstract:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    count += 1
            time.sleep(pause)

    print(f"Saved {count} records to {output}")


if __name__ == "__main__":
    main()
