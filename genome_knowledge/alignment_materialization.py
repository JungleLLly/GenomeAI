from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

from genome_data.schema import BioTextRecord, Modality, SequenceRecord
from .alignment import ModalityEntityBinding, build_graph_alignment_pairs
from .alignment_dataset import build_alignment_dataset
from .graph import BioKnowledgeGraph

SPLITS = ("train", "validation", "test")
MODALITIES = tuple(item.value for item in Modality)


def _read_jsonl(path: str | Path):
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(source)
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source}:{line_number}: invalid JSON") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{source}:{line_number}: expected JSON object")
            yield line_number, row


def _load_records(record_paths: Mapping[str, str | Path]):
    if set(record_paths) != set(MODALITIES):
        raise ValueError(f"record_paths must contain exactly {sorted(MODALITIES)}")
    records: dict[str, dict[str, SequenceRecord | BioTextRecord]] = {}
    splits: dict[str, str] = {}
    counts: dict[str, int] = {}
    for modality in MODALITIES:
        records[modality] = {}
        for line_number, row in _read_jsonl(record_paths[modality]):
            try:
                if modality == Modality.TEXT.value:
                    record = BioTextRecord.from_dict(row)
                else:
                    record = SequenceRecord.from_dict(row)
                    if record.modality.value != modality:
                        raise ValueError(f"record modality is {record.modality.value}, expected {modality}")
                if record.split not in SPLITS:
                    raise ValueError(f"record must have an explicit split in {SPLITS}")
                if record.record_id in records[modality]:
                    raise ValueError(f"duplicate record_id {record.record_id!r}")
                records[modality][record.record_id] = record
                previous = splits.setdefault(record.record_id, record.split)
                if previous != record.split:
                    raise ValueError(f"record_id {record.record_id!r} has conflicting splits")
            except Exception as exc:
                raise ValueError(f"{record_paths[modality]}:{line_number}: {exc}") from exc
        counts[modality] = len(records[modality])
    return records, splits, counts


def _load_bindings(path: str | Path, records, graph: BioKnowledgeGraph):
    bindings: list[ModalityEntityBinding] = []
    seen: set[tuple[str, str, str]] = set()
    binding_splits: dict[str, str] = {}
    stats = Counter()
    for line_number, row in _read_jsonl(path):
        try:
            binding = ModalityEntityBinding(
                record_id=row["record_id"],
                modality=row["modality"],
                entity_id=row["entity_id"],
                split=row.get("split"),
            )
            modality = binding.modality.value
            if binding.entity_id not in graph.entities:
                raise ValueError(f"unknown graph entity {binding.entity_id!r}")
            if binding.record_id not in records[modality]:
                raise ValueError(f"missing {modality} record {binding.record_id!r}")
            record = records[modality][binding.record_id]
            record_split = record.split
            if binding.split is not None and binding.split != record_split:
                raise ValueError(
                    f"binding split {binding.split!r} conflicts with record split {record_split!r}"
                )
            key = (modality, binding.record_id, binding.entity_id)
            if key in seen:
                stats["duplicate_bindings"] += 1
                continue
            seen.add(key)
            previous = binding_splits.setdefault(binding.record_id, record_split)
            if previous != record_split:
                raise ValueError(f"record {binding.record_id!r} is assigned to multiple splits")
            bindings.append(ModalityEntityBinding(
                record_id=binding.record_id, modality=modality,
                entity_id=binding.entity_id, split=record_split,
            ))
            stats["bindings"] += 1
        except Exception as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return bindings, dict(stats)


def _count_split_conflicts(graph: BioKnowledgeGraph, bindings: Iterable[ModalityEntityBinding]) -> int:
    by_entity: dict[str, list[ModalityEntityBinding]] = defaultdict(list)
    for binding in bindings:
        by_entity[binding.entity_id].append(binding)
    conflicts = 0
    for relation in graph.relations.values():
        left = by_entity.get(relation.source_id, ())
        right = by_entity.get(relation.target_id, ())
        for source in left:
            for target in right:
                # Same-modality combinations are not candidate pairs because
                # build_graph_alignment_pairs excludes them by default.
                if source.modality == target.modality:
                    continue
                if source.split != target.split:
                    conflicts += 1
    return conflicts


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(temp, path)


def materialize_real_data_alignment(
    *,
    graph_path: str | Path,
    bindings_path: str | Path,
    record_paths: Mapping[str, str | Path],
    output_path: str | Path,
    audit_path: str | Path | None = None,
) -> dict[str, Any]:
    """Materialize evidence-backed graph pairs against canonical records.

    Every binding is explicit and must resolve to an existing record and graph
    entity. Every emitted pair carries relation evidence and a single split.
    No identity is inferred from names, sequence similarity, or row order.
    """
    graph_source = Path(graph_path)
    if not graph_source.is_file():
        raise FileNotFoundError(graph_source)
    graph = BioKnowledgeGraph.from_json(graph_source.read_text(encoding="utf-8"))
    records, record_splits, record_counts = _load_records(record_paths)
    bindings, binding_stats = _load_bindings(bindings_path, records, graph)
    split_conflicts = _count_split_conflicts(graph, bindings)

    pairs = build_graph_alignment_pairs(graph, bindings)
    dataset = build_alignment_dataset(pairs, record_splits=record_splits)
    output = Path(output_path)
    _write_jsonl(output, (example.to_dict() for example in dataset.examples))

    bound_by_modality = Counter(binding.modality.value for binding in bindings)
    participating = Counter()
    for example in dataset.examples:
        pair = example.pair
        participating[str(pair["source_modality"])] += 1
        participating[str(pair["target_modality"])] += 1

    relation_ids = {str(example.pair["relation_id"]) for example in dataset.examples}
    evidence_items = sum(len(example.pair.get("evidence", [])) for example in dataset.examples)
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "graph": {
            "path": str(graph_source),
            "entity_count": len(graph.entities),
            "relation_count": len(graph.relations),
            "relations_used": len(relation_ids),
        },
        "records": {
            modality: {
                "available": record_counts[modality],
                "bound": bound_by_modality[modality],
                "participating_in_pairs": participating[modality],
            }
            for modality in MODALITIES
        },
        "bindings": binding_stats,
        "alignment": {
            "pair_count": len(dataset.examples),
            "split_counts": dataset.split_counts,
            "relation_count": len(relation_ids),
            "evidence_reference_count": evidence_items,
            "cross_split_candidates_excluded": split_conflicts,
            "examples_with_missing_evidence": sum(
                1 for example in dataset.examples if not example.pair.get("evidence")
            ),
        },
        "policy": [
            "Only explicit record-to-graph-entity bindings are accepted.",
            "Graph relation direction, relation ID, qualifiers, and evidence are preserved.",
            "Pairs with endpoints in different splits are excluded.",
            "Every emitted pair has both endpoints resolved to canonical records in the same split.",
            "No biological identity is inferred from names, sequence similarity, or row order.",
            "The output contains positive metadata pairs only; it does not create negatives or train a model.",
        ],
        "output_path": str(output),
    }
    report_target = Path(audit_path) if audit_path is not None else output.with_name("alignment_audit.json")
    report_target.parent.mkdir(parents=True, exist_ok=True)
    report_target.write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    report["audit_path"] = str(report_target)
    return report
