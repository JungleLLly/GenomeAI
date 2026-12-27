"""Create train/validation text files from PubMed JSONL, splitting by record first."""
from __future__ import annotations
import argparse
import json
import random
import re
from pathlib import Path


def normalize(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_abstract(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return normalize(value)
    if isinstance(value, list):
        sections = []
        for section in value:
            if not isinstance(section, dict):
                raise TypeError("abstract list items must be objects with label/text fields")
            label = section.get("label", "")
            text = section.get("text", "")
            if not isinstance(label, str) or not isinstance(text, str):
                raise TypeError("abstract section label and text must be strings")
            if text:
                sections.append(f"{label}: {text}" if label else text)
        return normalize(" ".join(sections))
    raise TypeError(
        f"abstract must be a string, a list of section objects, or null; "
        f"got {type(value).__name__}"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True, help="Training corpus text path")
    p.add_argument("--validation-output", default=None)
    p.add_argument("--validation-fraction", type=float, default=0.05)
    p.add_argument("--min-chars", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if not 0.0 <= args.validation_fraction < 0.5:
        raise ValueError("--validation-fraction must be in [0, 0.5)")

    rows = []
    seen = set()
    with Path(args.input).open(encoding="utf-8") as inp:
        for line in inp:
            row = json.loads(line)
            title = normalize(row.get("title", ""))
            abstract = normalize_abstract(row.get("abstract", ""))
            text = normalize(f"Title: {title}\nAbstract: {abstract}")
            if len(text) < args.min_chars:
                continue
            key = row.get("pmid") or text
            if key in seen:
                continue
            seen.add(key)
            rows.append(text)

    random.Random(args.seed).shuffle(rows)
    val_count = int(len(rows) * args.validation_fraction) if args.validation_output else 0
    val_rows = rows[:val_count]
    train_rows = rows[val_count:]

    train_path = Path(args.output)
    train_path.parent.mkdir(parents=True, exist_ok=True)
    train_path.write_text("\n\n".join(train_rows), encoding="utf-8")

    if args.validation_output:
        val_path = Path(args.validation_output)
        val_path.parent.mkdir(parents=True, exist_ok=True)
        val_path.write_text("\n\n".join(val_rows), encoding="utf-8")

    print(f"Train documents: {len(train_rows)}")
    print(f"Validation documents: {len(val_rows)}")
    print(f"Training corpus: {train_path}")
    if args.validation_output:
        print(f"Validation corpus: {args.validation_output}")


if __name__ == "__main__":
    main()
