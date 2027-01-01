from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

SPLITS = ("train", "validation", "test")
CONFIG = {
    "rna": {
        "key": "transcript_id",
        "alphabet": set("ACGUN"),
        "train": "data/processed/rna/train.jsonl",
        "validation": "data/processed/rna/full/validation.jsonl",
        "test": "data/processed/rna/full/test.jsonl",
    },
    "protein": {
        "key": "protein_id",
        "alphabet": set("ACDEFGHIKLMNPQRSTVWYBZJXUO"),
        "train": "data/processed/protein/train.jsonl",
        "validation": "data/processed/protein/full/validation.jsonl",
        "test": "data/processed/protein/full/test.jsonl",
    },
}
MAX_SAMPLES = 50


def digest_text(value: str) -> str:
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def stable_split(identifier: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{identifier}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / (1 << 64)
    return "train" if value < 0.80 else "validation" if value < 0.90 else "test"


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def add_issue(report: dict[str, Any], kind: str, detail: str) -> None:
    report["counts"][kind] += 1
    if len(report["samples"]) < MAX_SAMPLES:
        report["samples"].append({"type": kind, "detail": detail})


def open_db(path: Path) -> sqlite3.Connection:
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("""CREATE TABLE entities(
        split TEXT, entity_id TEXT, sequence_hash TEXT, sequence_length INTEGER,
        keep INTEGER, reason TEXT, rows INTEGER,
        PRIMARY KEY(split, entity_id))""")
    db.execute("""CREATE TABLE winners(
        sequence_hash TEXT PRIMARY KEY, split TEXT, entity_id TEXT)""")
    return db


def finish_entity(db: sqlite3.Connection, current: dict[str, Any] | None,
                  report: dict[str, Any]) -> None:
    if current is None:
        return
    split, entity_id = current["split"], current["id"]
    if not current["valid"]:
        db.execute(
            "INSERT OR REPLACE INTO entities VALUES(?,?,?,?,?,?,?)",
            (split, entity_id, None, None, 0, current["reason"] or "invalid_entity", current["rows"]),
        )
        report["counts"]["entities_invalid"] += 1
        return

    sequence = current["sequence"]
    sequence_hash = digest_text(sequence)
    cursor = db.execute(
        "INSERT OR IGNORE INTO winners VALUES(?,?,?)",
        (sequence_hash, split, entity_id),
    )
    keep = cursor.rowcount == 1
    reason = None if keep else "duplicate_full_sequence"
    db.execute(
        "INSERT OR REPLACE INTO entities VALUES(?,?,?,?,?,?,?)",
        (split, entity_id, sequence_hash, len(sequence), int(keep), reason, current["rows"]),
    )
    report["counts"]["entities_valid"] += 1
    report["counts"]["entities_kept" if keep else "entities_excluded_duplicate"] += 1
    if not keep:
        winner = db.execute(
            "SELECT split, entity_id FROM winners WHERE sequence_hash=?", (sequence_hash,)
        ).fetchone()
        add_issue(report, "duplicate_full_sequence",
                  f"{split}:{entity_id} duplicates {winner[0]}:{winner[1]} sha256={sequence_hash}")


def validate_window(record: dict[str, Any], split: str, identifier: str,
                    alphabet: set[str], seed: int) -> str | None:
    sequence = record.get("sequence")
    if not isinstance(sequence, str) or not sequence or not sequence.isascii():
        return "empty or non-ASCII sequence"
    if set(sequence) - alphabet:
        return f"invalid sequence symbols: {sorted(set(sequence) - alphabet)}"
    start, end, length = record.get("start"), record.get("end"), record.get("length")
    if not all(isinstance(x, int) and not isinstance(x, bool) for x in (start, end, length)):
        return "start/end/length must be integers"
    if start < 0 or end <= start or end - start != len(sequence) or length != len(sequence):
        return "coordinate/length mismatch"
    if record.get("split") != split:
        return f"split label mismatch: {record.get('split')!r}"
    if stable_split(identifier, seed) != split:
        return "entity violates stable SHA256 80/10/10 split assignment"
    if record.get("sha256") != digest_text(sequence):
        return "sequence SHA256 mismatch"
    return None


def begin_entity(record: dict[str, Any], split: str, key: str,
                 alphabet: set[str], seed: int) -> tuple[dict[str, Any] | None, str | None]:
    identifier = record.get(key)
    if not isinstance(identifier, str) or not identifier.strip():
        return None, f"missing/invalid {key}"
    error = validate_window(record, split, identifier, alphabet, seed)
    if error:
        return {
            "id": identifier, "split": split, "sequence": "", "end": 0,
            "rows": 1, "valid": False, "reason": error, "metadata": {},
        }, error
    return {
        "id": identifier, "split": split, "sequence": record["sequence"],
        "start": record["start"], "end": record["end"],
        "rows": 1, "valid": True, "reason": None,
        "metadata": (record.get("gene_id", ""), record.get("gene_name", "")),
    }, None


def append_window(current: dict[str, Any], record: dict[str, Any],
                  alphabet: set[str], seed: int) -> str | None:
    current["rows"] += 1
    error = validate_window(record, current["split"], current["id"], alphabet, seed)
    if error:
        return error
    if (record.get("gene_id", ""), record.get("gene_name", "")) != current["metadata"]:
        return "gene metadata changes within entity"

    start, end, sequence = record["start"], record["end"], record["sequence"]
    entity_start = current["start"]
    if start < entity_start:
        return "window starts before the first entity window"
    if start > current["end"]:
        return "gap between consecutive windows"

    # Some RNA FASTA records produce a final window fully contained in the
    # preceding stride window (e.g. 0-4096, 2048-6144, 4096-6144).
    # Such a window is valid when every base agrees with the reconstructed
    # sequence; it contributes no new sequence and must not invalidate entity.
    if end <= current["end"]:
        offset = start - entity_start
        existing = current["sequence"][offset:offset + len(sequence)]
        if existing != sequence:
            return "fully-contained window conflicts with reconstructed sequence"
        return None

    if start == current["end"]:
        current["sequence"] += sequence
        current["end"] = end
        return None

    overlap = current["end"] - start
    if overlap <= 0:
        return "invalid overlap"
    if current["sequence"][-overlap:] != sequence[:overlap]:
        return "overlapping window bases/residues do not match"
    current["sequence"] += sequence[overlap:]
    current["end"] = end
    return None


def scan_split(db: sqlite3.Connection, path: Path, split: str,
               modality: str, seed: int) -> dict[str, Any]:
    cfg = CONFIG[modality]
    report: dict[str, Any] = {
        "path": str(path), "exists": path.is_file(), "rows_read": 0,
        "entities_seen": 0, "counts": Counter(), "samples": [],
    }
    if not path.is_file():
        add_issue(report, "missing_input_file", str(path))
        report["counts"] = dict(report["counts"])
        return report

    current: dict[str, Any] | None = None
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, 1):
            if not raw.strip():
                add_issue(report, "blank_lines", f"line {line_number}")
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                add_issue(report, "malformed_json", f"line {line_number}: {exc.msg}")
                continue
            if not isinstance(record, dict):
                add_issue(report, "non_object_records", f"line {line_number}")
                continue
            report["rows_read"] += 1
            identifier = record.get(cfg["key"])

            if current is None or identifier != current["id"]:
                finish_entity(db, current, report)
                report["entities_seen"] += 1
                current, error = begin_entity(record, split, cfg["key"], cfg["alphabet"], seed)
                if error:
                    add_issue(report, "invalid_windows", f"line {line_number}: {error}")
                if current is not None:
                    if identifier in seen_ids:
                        current["valid"] = False
                        current["reason"] = "entity rows are not contiguous"
                        add_issue(report, "non_contiguous_entities",
                                  f"line {line_number}: {identifier}")
                    seen_ids.add(identifier)
            elif current is not None and current["valid"]:
                error = append_window(current, record, cfg["alphabet"], seed)
                if error:
                    current["valid"] = False
                    current["reason"] = error
                    add_issue(report, "invalid_windows", f"line {line_number}: {error}")
            elif current is not None:
                current["rows"] += 1

    finish_entity(db, current, report)
    db.commit()
    report["counts"] = dict(report["counts"])
    report["size_bytes"] = path.stat().st_size
    report["file_sha256"] = digest_file(path)
    return report


def write_output(db: sqlite3.Connection, source: Path, destination: Path,
                 split: str, key: str, overwrite: bool) -> dict[str, Any]:
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Output exists (use --overwrite): {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{destination.name}.",
                                     suffix=".tmp", dir=destination.parent)
    os.close(fd)
    temp_path = Path(temp_name)
    written = excluded = missing_id = 0
    try:
        with source.open("r", encoding="utf-8") as src, temp_path.open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:
            for raw in src:
                try:
                    record = json.loads(raw)
                except json.JSONDecodeError:
                    excluded += 1
                    continue
                if not isinstance(record, dict):
                    excluded += 1
                    continue
                identifier = record.get(key)
                if not isinstance(identifier, str):
                    missing_id += 1
                    excluded += 1
                    continue
                row = db.execute(
                    "SELECT keep FROM entities WHERE split=? AND entity_id=?",
                    (split, identifier),
                ).fetchone()
                if row is not None and row[0] == 1:
                    dst.write(raw if raw.endswith("\n") else raw + "\n")
                    written += 1
                else:
                    excluded += 1
        os.replace(temp_path, destination)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    return {
        "path": str(destination), "rows_written": written, "rows_excluded": excluded,
        "rows_missing_entity_id": missing_id, "size_bytes": destination.stat().st_size,
        "sha256": digest_file(destination),
    }


def filter_modality(modality: str, inputs: dict[str, Path], output_dir: Path,
                    seed: int, overwrite: bool) -> dict[str, Any]:
    cfg = CONFIG[modality]
    outputs = {split: output_dir / f"{split}.jsonl" for split in SPLITS}
    if {p.resolve() for p in inputs.values()} & {p.resolve() for p in outputs.values()}:
        raise ValueError("Output paths must not overwrite source files")
    if not overwrite:
        existing = [str(p) for p in outputs.values() if p.exists()]
        if existing:
            raise FileExistsError("Output exists; choose a new directory or --overwrite: " + ", ".join(existing))

    with tempfile.TemporaryDirectory(prefix=f"genomeai_{modality}_filter_") as temp_dir:
        db = open_db(Path(temp_dir) / "filter.sqlite3")
        try:
            scans = {
                split: scan_split(db, inputs[split], split, modality, seed)
                for split in SPLITS
            }
            output_reports = {
                split: write_output(db, inputs[split], outputs[split], split, cfg["key"], overwrite)
                for split in SPLITS if inputs[split].is_file()
            }
            kept = {
                split: db.execute("SELECT COUNT(*) FROM entities WHERE split=? AND keep=1",
                                  (split,)).fetchone()[0]
                for split in SPLITS
            }
            totals = {
                split: db.execute("SELECT COUNT(*) FROM entities WHERE split=?",
                                  (split,)).fetchone()[0]
                for split in SPLITS
            }
            excluded_reasons = {
                str(reason): count for reason, count in db.execute(
                    "SELECT reason, COUNT(*) FROM entities WHERE keep=0 GROUP BY reason"
                ).fetchall()
            }
        finally:
            db.close()

    hard_errors = sum(
        sum(count for kind, count in scan["counts"].items()
            if kind in {"missing_input_file", "malformed_json", "blank_lines",
                        "non_object_records", "invalid_windows", "non_contiguous_entities"})
        for scan in scans.values()
    )
    return {
        "schema_version": 1,
        "modality": modality,
        "seed": seed,
        "policy": {
            "duplicate_unit": "reconstructed complete entity sequence, not individual windows",
            "priority": ["train", "validation", "test"],
            "within_split": "first entity in source order is retained",
            "invalid_entity": "exclude all windows for the entity if any window is invalid",
            "sequence_duplicate": "retain one exact full-sequence SHA256; exclude lower-priority split copies",
        },
        "status": "PASS" if hard_errors == 0 and len(output_reports) == 3 else "REVIEW",
        "summary": {
            "entities_before": totals, "entities_kept": kept,
            "entities_excluded_by_reason": excluded_reasons,
            "rows_read": sum(x["rows_read"] for x in scans.values()),
            "rows_written": sum(x["rows_written"] for x in output_reports.values()),
            "rows_excluded": sum(x["rows_excluded"] for x in output_reports.values()),
        },
        "inputs": scans,
        "outputs": output_reports,
        "scope": "Read-only source processing. No gene/accession inference, source deletion, or Unified Dataset changes.",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter invalid entities and exact full-sequence duplicates across RNA/protein splits."
    )
    parser.add_argument("--modality", choices=tuple(CONFIG), required=True)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--test", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    defaults = CONFIG[args.modality]
    inputs = {
        "train": args.train or Path(defaults["train"]),
        "validation": args.validation or Path(defaults["validation"]),
        "test": args.test or Path(defaults["test"]),
    }
    report = filter_modality(args.modality, inputs, args.output_dir, args.seed, args.overwrite)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Status: {report['status']}")
    print(f"Report written: {args.report}")
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
