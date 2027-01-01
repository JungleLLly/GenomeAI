from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

SPLITS = ("train", "validation", "test")
MODALITIES = ("dna", "rna", "protein", "text")
SPLIT_BITS = {split: 1 << index for index, split in enumerate(SPLITS)}


def digest_bytes(value: str) -> str:
    """Match genome_data.schema.SequenceRecord.content_sha256 exactly."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_records(path: Path) -> Iterator[tuple[int, str, dict[str, Any]]]:
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                raise ValueError(f"{path}:{line_number}: blank lines are not allowed")
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: record must be a JSON object")
            yield line_number, raw, row


def record_digest(modality: str, row: dict[str, Any], path: Path, line: int) -> tuple[str, str, str]:
    row_modality = row.get("modality")
    if row_modality != modality:
        raise ValueError(
            f"{path}:{line}: expected modality {modality!r}, got {row_modality!r}"
        )
    split = row.get("split")
    if split not in SPLITS:
        raise ValueError(f"{path}:{line}: invalid split {split!r}")
    record_id = row.get("record_id")
    if not isinstance(record_id, str) or not record_id.strip():
        raise ValueError(f"{path}:{line}: record_id must be a non-empty string")

    field = "sequence" if modality in {"dna", "rna", "protein"} else "text"
    value = row.get(field)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path}:{line}: {field} must be a non-empty string")
    # Do not normalize case, whitespace, or symbols: this is the converter's exact hash rule.
    return digest_bytes(value), split, record_id


def create_index(db: sqlite3.Connection, input_files: dict[str, Path]) -> dict[str, Any]:
    db.executescript("""
        CREATE TABLE content_groups (
            modality TEXT NOT NULL,
            digest TEXT NOT NULL,
            split_mask INTEGER NOT NULL,
            occurrences INTEGER NOT NULL,
            PRIMARY KEY (modality, digest)
        );
        CREATE TABLE occurrences (
            modality TEXT NOT NULL,
            digest TEXT NOT NULL,
            split TEXT NOT NULL,
            line_number INTEGER NOT NULL,
            record_id TEXT NOT NULL
        );
        CREATE INDEX occurrence_group_idx
            ON occurrences(modality, digest, line_number);
    """)
    source_stats: dict[str, Any] = {}
    for modality, path in input_files.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        rows = 0
        with path.open("rb") as handle:
            source_hash = hashlib.sha256()
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                source_hash.update(chunk)
        source_sha256 = source_hash.hexdigest()

        for line_number, _raw, row in iter_records(path):
            digest, split, record_id = record_digest(modality, row, path, line_number)
            bit = SPLIT_BITS[split]
            db.execute(
                """INSERT INTO content_groups(modality,digest,split_mask,occurrences)
                   VALUES(?,?,?,1)
                   ON CONFLICT(modality,digest) DO UPDATE SET
                     split_mask = content_groups.split_mask | excluded.split_mask,
                     occurrences = content_groups.occurrences + 1""",
                (modality, digest, bit),
            )
            db.execute(
                "INSERT INTO occurrences VALUES(?,?,?,?,?)",
                (modality, digest, split, line_number, record_id),
            )
            rows += 1
        db.commit()
        source_stats[modality] = {
            "path": str(path),
            "rows": rows,
            "size_bytes": path.stat().st_size,
            "sha256": source_sha256,
        }
    return source_stats


def splits_from_mask(mask: int) -> list[str]:
    return [split for split in SPLITS if mask & SPLIT_BITS[split]]


def is_cross_split(db: sqlite3.Connection, modality: str, digest: str) -> bool:
    row = db.execute(
        "SELECT split_mask FROM content_groups WHERE modality=? AND digest=?",
        (modality, digest),
    ).fetchone()
    return row is not None and row[0].bit_count() > 1


def emit_duplicate_audits(
    db: sqlite3.Connection, stage: Path
) -> tuple[dict[str, Any], int]:
    group_counts: Counter[str] = Counter()
    group_split_counts: Counter[str] = Counter()
    excluded_by_split: Counter[str] = Counter()
    excluded_records = 0
    groups_path = stage / "cross_split_duplicate_groups.jsonl"
    records_path = stage / "excluded_records.jsonl"

    with groups_path.open("w", encoding="utf-8", newline="\n") as groups_out, \
         records_path.open("w", encoding="utf-8", newline="\n") as records_out:
        cursor = db.execute(
            """SELECT modality,digest,split_mask,occurrences
               FROM content_groups
               WHERE split_mask IN (3,5,6,7)
               ORDER BY modality,digest"""
        )
        for modality, digest, mask, occurrence_count in cursor:
            splits = splits_from_mask(mask)
            combo = "+".join(splits)
            group_counts[modality] += 1
            group_split_counts[f"{modality}:{combo}"] += 1
            occurrences = db.execute(
                """SELECT split,line_number,record_id FROM occurrences
                   WHERE modality=? AND digest=? ORDER BY line_number""",
                (modality, digest),
            ).fetchall()
            group = {
                "modality": modality,
                "sha256": digest,
                "splits": splits,
                "occurrence_count": occurrence_count,
                "records": [
                    {"split": split, "line_number": line, "record_id": record_id}
                    for split, line, record_id in occurrences
                ],
            }
            groups_out.write(json.dumps(group, ensure_ascii=False, sort_keys=True) + "\n")
            for split, line, record_id in occurrences:
                records_out.write(json.dumps({
                    "modality": modality,
                    "sha256": digest,
                    "split": split,
                    "line_number": line,
                    "record_id": record_id,
                    "reason": "identical_content_in_multiple_splits",
                }, ensure_ascii=False, sort_keys=True) + "\n")
                excluded_by_split[f"{modality}:{split}"] += 1
                excluded_records += 1

    return {
        "duplicate_groups_by_modality": dict(sorted(group_counts.items())),
        "duplicate_groups_by_modality_and_split_combination": dict(sorted(group_split_counts.items())),
        "excluded_records_by_modality_and_split": dict(sorted(excluded_by_split.items())),
        "duplicate_group_count": sum(group_counts.values()),
        "excluded_record_count": excluded_records,
        "duplicate_groups_file": groups_path.name,
        "excluded_records_file": records_path.name,
    }, excluded_records


def write_filtered_outputs(
    db: sqlite3.Connection,
    input_files: dict[str, Path],
    stage: Path,
) -> dict[str, Any]:
    output_stats: dict[str, Any] = {}
    for modality, source in input_files.items():
        destination = stage / f"{modality}.jsonl"
        digest = hashlib.sha256()
        rows_read = rows_written = rows_excluded = 0
        excluded_by_split: Counter[str] = Counter()
        with source.open("r", encoding="utf-8") as src, destination.open(
            "w", encoding="utf-8", newline="\n"
        ) as dst:
            for line_number, raw in enumerate(src, start=1):
                row = json.loads(raw)
                content_hash, split, record_id = record_digest(
                    modality, row, source, line_number
                )
                rows_read += 1
                if is_cross_split(db, modality, content_hash):
                    rows_excluded += 1
                    excluded_by_split[split] += 1
                    continue
                dst.write(raw if raw.endswith("\n") else raw + "\n")
                digest.update((raw if raw.endswith("\n") else raw + "\n").encode("utf-8"))
                rows_written += 1
        output_stats[modality] = {
            "path": destination.name,
            "rows_read": rows_read,
            "rows_written": rows_written,
            "rows_excluded": rows_excluded,
            "excluded_by_split": dict(sorted(excluded_by_split.items())),
            "size_bytes": destination.stat().st_size,
            "sha256": digest.hexdigest(),
        }
    return output_stats


def verify_no_cross_split_duplicates(
    db: sqlite3.Connection, output_files: dict[str, Path]
) -> dict[str, Any]:
    db.execute("DROP TABLE occurrences")
    db.execute("DROP TABLE content_groups")
    db.executescript("""
        CREATE TABLE content_groups (
            modality TEXT NOT NULL,
            digest TEXT NOT NULL,
            split_mask INTEGER NOT NULL,
            occurrences INTEGER NOT NULL,
            PRIMARY KEY (modality, digest)
        );
        CREATE TABLE occurrences (
            modality TEXT NOT NULL,
            digest TEXT NOT NULL,
            split TEXT NOT NULL,
            line_number INTEGER NOT NULL,
            record_id TEXT NOT NULL
        );
    """)
    source_stats = create_index(db, output_files)
    duplicates = db.execute(
        "SELECT COUNT(*) FROM content_groups WHERE split_mask IN (3,5,6,7)"
    ).fetchone()[0]
    return {
        "cross_split_duplicate_group_count": duplicates,
        "rows_by_modality": {modality: stats["rows"] for modality, stats in source_stats.items()},
        "status": "PASS" if duplicates == 0 else "FAIL",
    }


def filter_dataset(input_dir: Path, output_dir: Path) -> dict[str, Any]:
    input_dir = input_dir.resolve()
    output_dir = output_dir.resolve()
    if input_dir == output_dir or input_dir in output_dir.parents:
        raise ValueError("Output directory must not be the input directory or inside it")
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    input_files = {
        modality: input_dir / f"{modality}.jsonl"
        for modality in MODALITIES
        if (input_dir / f"{modality}.jsonl").is_file()
    }
    if not input_files:
        raise FileNotFoundError(f"No modality JSONL files found in {input_dir}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent))
    try:
        with tempfile.TemporaryDirectory(prefix="genomeai_cross_split_") as temp_dir:
            db = sqlite3.connect(Path(temp_dir) / "content_index.sqlite3")
            try:
                source_stats = create_index(db, input_files)
                audit_stats, _ = emit_duplicate_audits(db, stage)
                output_stats = write_filtered_outputs(db, input_files, stage)
                output_files = {
                    modality: stage / f"{modality}.jsonl" for modality in input_files
                }
                verification = verify_no_cross_split_duplicates(db, output_files)
                if verification["status"] != "PASS":
                    raise RuntimeError(
                        "Filtered output still contains cross-split content duplicates"
                    )
            finally:
                db.close()

        # Detect source mutation during processing before publishing the staged directory.
        for modality, path in input_files.items():
            if digest_file(path) != source_stats[modality]["sha256"]:
                raise RuntimeError(f"Input changed while processing: {path}")

        report = {
            "schema_version": 1,
            "policy": {
                "hash": "SHA256(sequence.encode('utf-8')) for dna/rna/protein; SHA256(text.encode('utf-8')) for text",
                "normalization": "none; exact UTF-8 payload bytes are hashed",
                "exclusion": "exclude every occurrence of a (modality, content_sha256) group appearing in more than one split",
                "within_split_duplicates": "preserved",
                "metadata_identity_inference": "none",
                "source_mutation": "none",
            },
            "inputs": source_stats,
            "outputs": output_stats,
            "audit": audit_stats,
            "verification": verification,
        }
        (stage / "filter_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(stage, output_dir)
        report["report_path"] = str(output_dir / "filter_report.json")
        return report
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Exclude all canonical records whose exact content occurs in multiple splits. "
            "Within-split duplicates are retained."
        )
    )
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = filter_dataset(args.input_dir, args.output_dir)
    print(json.dumps({
        "audit": report["audit"],
        "verification": report["verification"],
        "report_path": report["report_path"],
    }, ensure_ascii=False, indent=2))
    return 0 if report["verification"]["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
