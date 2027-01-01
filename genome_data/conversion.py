from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

from .adapters import LegacyJSONLSequenceSource
from .schema import BioTextRecord, SequenceRecord

SPLITS = ("train", "validation", "test")
SEQUENCE_MODALITIES = ("dna", "rna", "protein")


def stable_split(identifier: str, seed: int = 42) -> str:
    """Stable 80/10/10 assignment for records without a source split."""
    if not isinstance(identifier, str) or not identifier.strip():
        raise ValueError("A non-empty identifier is required for split assignment.")
    digest = hashlib.sha256(f"{seed}:{identifier}".encode("utf-8")).digest()
    value = int.from_bytes(digest[:8], "big") / (1 << 64)
    if value < 0.80:
        return "train"
    if value < 0.90:
        return "validation"
    return "test"


def _read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: each row must be a JSON object")
            yield line_number, row


def _replace_sequence_split(record: SequenceRecord, split: str) -> SequenceRecord:
    payload = record.to_dict()
    payload["split"] = split
    return SequenceRecord.from_dict(payload)


def _sequence_records(
    paths: Iterable[str | Path], modality: str, source_name: str | None, seed: int
) -> tuple[list[SequenceRecord], dict[str, int]]:
    records: dict[str, SequenceRecord] = {}
    stats = Counter()
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        legacy_adapter = LegacyJSONLSequenceSource(path, modality, source_name)
        for line_number, row in _read_jsonl(path):
            try:
                if {"record_id", "modality", "entity", "sequence_metadata"}.issubset(row):
                    record = SequenceRecord.from_dict(row)
                    if record.modality.value != modality:
                        raise ValueError(
                            f"expected modality {modality!r}, got {record.modality.value!r}"
                        )
                else:
                    # Reuse the project's tested legacy field mapping without rewriting source data.
                    record = legacy_adapter._convert(row)
                split = record.split or stable_split(record.record_id, seed)
                if split not in SPLITS:
                    raise ValueError(f"unsupported split {split!r}")
                if record.split != split:
                    record = _replace_sequence_split(record, split)
            except Exception as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc

            serialized = json.dumps(record.to_dict(), sort_keys=True, ensure_ascii=False)
            previous = records.get(record.record_id)
            if previous is not None:
                if json.dumps(previous.to_dict(), sort_keys=True, ensure_ascii=False) != serialized:
                    raise ValueError(f"Conflicting duplicate record_id: {record.record_id}")
                stats["duplicate_identical_record_ids"] += 1
                continue
            records[record.record_id] = record
            stats[f"split_{split}"] += 1
            stats["records"] += 1
    return [records[key] for key in sorted(records)], dict(stats)


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return " ".join(value.replace("\x00", " ").split())
    if isinstance(value, list):
        sections: list[str] = []
        for section in value:
            if not isinstance(section, dict):
                raise TypeError("abstract list items must be objects")
            label, text = section.get("label", ""), section.get("text", "")
            if not isinstance(label, str) or not isinstance(text, str):
                raise TypeError("abstract label and text must be strings")
            if text.strip():
                sections.append(f"{label.strip()}: {text.strip()}" if label.strip() else text.strip())
        return " ".join(" ".join(sections).split())
    raise TypeError("text fields must be strings, lists of sections, or null")


def _text_records(
    paths: Iterable[str | Path], seed: int, min_chars: int
) -> tuple[list[BioTextRecord], dict[str, int]]:
    records: dict[str, BioTextRecord] = {}
    stats = Counter()
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        for line_number, row in _read_jsonl(path):
            title = _normalize_text(row.get("title"))
            abstract = _normalize_text(row.get("abstract"))
            text = _normalize_text(f"Title: {title}\nAbstract: {abstract}")
            if len(text) < min_chars:
                stats["excluded_short_text"] += 1
                continue
            pmid = row.get("pmid")
            accession = str(pmid).strip() if pmid is not None else ""
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            record_id = f"pubmed:{accession}" if accession else f"pubmed:sha256:{digest}"
            split = stable_split(accession or digest, seed)
            record = BioTextRecord(
                record_id=record_id, text=text, title=title or None,
                abstract=abstract or None, source="PubMed",
                source_accession=accession or None, split=split,
                attributes={
                    key: row[key] for key in ("journal", "publication_date", "doi", "language")
                    if key in row
                },
            )
            previous = records.get(record_id)
            if previous is not None:
                if previous != record:
                    raise ValueError(
                        f"{path}:{line_number}: conflicting duplicate text record_id {record_id}"
                    )
                stats["duplicate_identical_record_ids"] += 1
                continue
            records[record_id] = record
            stats[f"split_{split}"] += 1
            stats["records"] += 1
    return [records[key] for key in sorted(records)], dict(stats)


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
    os.replace(temp_path, path)


def _audit_records(
    records: Mapping[str, list[SequenceRecord] | list[BioTextRecord]]
) -> dict[str, Any]:
    report: dict[str, Any] = {"modalities": {}, "issues": []}
    content_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    parent_splits: dict[tuple[str, str], set[str]] = defaultdict(set)
    dna_intervals: dict[str, list[tuple[int, int, str, str]]] = defaultdict(list)

    for modality, items in records.items():
        split_counts = Counter()
        seen_content: dict[str, str] = {}
        duplicate_content = 0
        for item in items:
            split = item.split
            if split not in SPLITS:
                report["issues"].append(f"{modality}:{item.record_id}:invalid_split")
                continue
            split_counts[split] += 1
            if isinstance(item, SequenceRecord):
                # Recompute from the actual payload; source-provided hashes are metadata,
                # not an authority for leakage detection.
                digest = item.content_sha256()
                content_splits[(modality, digest)].add(split)
                if modality in {"rna", "protein"}:
                    # Group chunks/transcripts/proteins by their explicit gene ID
                    # when present; never derive it from names or sequence content.
                    parent_id = item.entity.gene_id or item.entity.entity_id
                    parent_splits[(modality, parent_id)].add(split)
                if modality == "dna" and item.coordinates is not None:
                    name = item.coordinates.sequence_name or item.entity.entity_id
                    dna_intervals[name].append((
                        item.coordinates.start, item.coordinates.end, split, item.record_id
                    ))
            else:
                digest = hashlib.sha256(item.text.encode("utf-8")).hexdigest()
                content_splits[("text", digest)].add(split)
            if digest in seen_content:
                duplicate_content += 1
            else:
                seen_content[digest] = item.record_id
        report["modalities"][modality] = {
            "records": len(items),
            "split_counts": {split: split_counts[split] for split in SPLITS},
            "unique_content_hashes": len(seen_content),
            "duplicate_content_records": duplicate_content,
        }

    cross_split_content = [
        {"modality": modality, "sha256": digest, "splits": sorted(splits)}
        for (modality, digest), splits in content_splits.items() if len(splits) > 1
    ]
    report["cross_split_content_duplicates"] = cross_split_content[:100]
    report["cross_split_content_duplicate_count"] = len(cross_split_content)
    parent_leaks = [
        {"modality": modality, "entity_id": entity_id, "splits": sorted(splits)}
        for (modality, entity_id), splits in parent_splits.items() if len(splits) > 1
    ]
    report["cross_split_parent_entities"] = parent_leaks[:100]
    report["cross_split_parent_entity_count"] = len(parent_leaks)

    overlaps = []
    for sequence_name, intervals in dna_intervals.items():
        ordered = sorted(intervals)
        active: list[tuple[int, int, str, str]] = []
        for current in ordered:
            start, end, split, record_id = current
            active = [item for item in active if item[1] > start]
            for other in active:
                if other[2] != split and min(end, other[1]) > max(start, other[0]):
                    overlaps.append({
                        "sequence_name": sequence_name,
                        "left_record_id": other[3],
                        "right_record_id": record_id,
                    })
            active.append(current)
    report["cross_split_dna_coordinate_overlaps"] = overlaps[:100]
    report["cross_split_dna_coordinate_overlap_count"] = len(overlaps)
    return report


def convert_multimodal_records(
    *,
    dna_inputs: Iterable[str | Path] = (),
    rna_inputs: Iterable[str | Path] = (),
    protein_inputs: Iterable[str | Path] = (),
    text_inputs: Iterable[str | Path] = (),
    output_dir: str | Path,
    seed: int = 42,
    min_text_chars: int = 1,
    sequence_source: str = "GenomeAI legacy preparation",
) -> dict[str, Any]:
    """Convert existing modality JSONL into canonical JSONL without mutating sources."""
    if min_text_chars < 1:
        raise ValueError("min_text_chars must be at least 1")
    inputs = {
        "dna": list(dna_inputs), "rna": list(rna_inputs),
        "protein": list(protein_inputs), "text": list(text_inputs),
    }
    if not any(inputs.values()):
        raise ValueError("At least one modality input file is required.")

    records: dict[str, list[SequenceRecord] | list[BioTextRecord]] = {}
    source_stats: dict[str, dict[str, int]] = {}
    for modality in SEQUENCE_MODALITIES:
        if inputs[modality]:
            records[modality], source_stats[modality] = _sequence_records(
                inputs[modality], modality, sequence_source, seed
            )
    if inputs["text"]:
        records["text"], source_stats["text"] = _text_records(
            inputs["text"], seed, min_text_chars
        )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    output_paths: dict[str, str] = {}
    for modality, items in records.items():
        path = output / f"{modality}.jsonl"
        rows = (
            item.to_dict() if isinstance(item, SequenceRecord) else asdict(item)
            for item in items
        )
        _write_jsonl(path, rows)
        output_paths[modality] = str(path)

    report = {
        "schema_version": "1.0", "seed": seed,
        "split_policy": "preserve source split; otherwise stable SHA-256 80/10/10 by record accession",
        "source_stats": source_stats, "outputs": output_paths,
        "audit": _audit_records(records),
        "notes": [
            "Source JSONL files are read-only; canonical outputs are written separately.",
            "Entity references preserve source identifiers and are not biological identity reconciliation.",
            "Cross-modal graph bindings and alignment pairs must come from audited evidence; this converter does not infer them.",
            "Cross-split duplicate content and parent-entity findings are reported for review and are not silently reassigned.",
        ],
    }
    report_path = output / "conversion_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report["report_path"] = str(report_path)
    return report
