#!/usr/bin/env python3
"""Export the text modality JSONL into split-specific plain-text corpora.

The source dataset is treated as read-only. Existing split assignments are
preserved exactly; records with missing/unknown splits fail closed.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

SPLITS = ("train", "validation", "test")


def prepare_text_corpus(source: Path, output_dir: Path, *, overwrite: bool = False) -> dict[str, Any]:
    source = source.resolve()
    output_dir = output_dir.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Source JSONL not found: {source}")
    if source == output_dir or source in output_dir.parents:
        raise ValueError("Output directory must not be the source file or one of its parents.")

    output_dir.mkdir(parents=True, exist_ok=True)
    targets = {split: output_dir / f"{split}.txt" for split in SPLITS}
    report_path = output_dir / "preparation_report.json"
    all_targets = [*targets.values(), report_path]
    existing = [p for p in all_targets if p.exists()]
    if existing and not overwrite:
        names = ", ".join(str(p) for p in existing)
        raise FileExistsError(f"Output files already exist (use --overwrite): {names}")

    counts: Counter[str] = Counter()
    chars: Counter[str] = Counter()
    empty: Counter[str] = Counter()
    missing: Counter[str] = Counter()
    min_chars: dict[str, int] = {}
    max_chars: Counter[str] = Counter()
    temp_paths: dict[Path, Path] = {}

    try:
        handles = {}
        for split, target in targets.items():
            fd, temp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=output_dir)
            temp_paths[target] = Path(temp_name)
            handles[split] = os.fdopen(fd, "w", encoding="utf-8", newline="\n")

        total = 0
        with source.open("r", encoding="utf-8") as src:
            for line_no, line in enumerate(src, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at line {line_no}: {exc}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"Expected a JSON object at line {line_no}.")

                split = record.get("split")
                if split not in SPLITS:
                    raise ValueError(
                        f"Invalid or missing split at line {line_no}: {split!r}; "
                        f"expected one of {SPLITS}."
                    )

                total += 1
                counts[split] += 1
                value = record.get("text")
                if not isinstance(value, str):
                    missing[split] += 1
                    continue
                document = value.strip()
                length = len(document)
                chars[split] += length
                if length == 0:
                    empty[split] += 1
                    continue

                min_chars[split] = min(min_chars.get(split, length), length)
                max_chars[split] = max(max_chars[split], length)
                handles[split].write(document)
                handles[split].write("\n\n")

        for handle in handles.values():
            handle.close()

        report: dict[str, Any] = {
            "source": str(source),
            "format": "UTF-8 plain text; documents separated by a blank line",
            "split_policy": "Preserve the source record's existing split; no resplitting.",
            "total_records": total,
            "written_documents": sum(counts[s] - missing[s] - empty[s] for s in SPLITS),
            "splits": {},
        }
        for split in SPLITS:
            report["splits"][split] = {
                "records": counts[split],
                "written_documents": counts[split] - missing[split] - empty[split],
                "characters": chars[split],
                "average_characters_per_record": round(chars[split] / counts[split], 2) if counts[split] else 0,
                "min_characters": min_chars.get(split),
                "max_characters": max_chars[split] if counts[split] else None,
                "empty_text": empty[split],
                "missing_or_non_string_text": missing[split],
            }

        fd, report_temp_name = tempfile.mkstemp(
            prefix=f".{report_path.name}.", suffix=".tmp", dir=output_dir
        )
        report_temp = Path(report_temp_name)
        temp_paths[report_path] = report_temp
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as out:
            json.dump(report, out, ensure_ascii=False, indent=2)
            out.write("\n")

        for target, temp in temp_paths.items():
            os.replace(temp, target)
        return report
    except Exception:
        for handle in locals().get("handles", {}).values():
            if not handle.closed:
                handle.close()
        for temp in temp_paths.values():
            temp.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Source unified text JSONL.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/text_training"))
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output files.")
    args = parser.parse_args()

    report = prepare_text_corpus(args.input, args.output_dir, overwrite=args.overwrite)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nPrepared corpora: {args.output_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
