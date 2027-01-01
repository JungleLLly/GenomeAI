from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any, Mapping

from genome_data.schema import BioTextRecord, Modality, SequenceRecord
from .alignment import ModalityEntityBinding
from .graph import BioKnowledgeGraph

SPLITS = ("train", "validation", "test")
MODALITIES = tuple(item.value for item in Modality)


def _jsonl(path: str | Path):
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
                raise ValueError(f"{source}:{line_number}: expected a JSON object")
            yield line_number, row


def audit_real_data_alignment_readiness(
    *,
    alignment_path: str | Path,
    graph_path: str | Path,
    bindings_path: str | Path,
    record_paths: Mapping[str, str | Path],
    batch_size: int = 8,
) -> dict[str, Any]:
    """Read-only structural audit of materialized, evidence-backed alignment data.

    This audit checks provenance/record traceability, split isolation, modality
    coverage, and whether directed modality-pair groups can form InfoNCE batches.
    It does not establish biological truth or model/checkpoint readiness.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 2:
        raise ValueError("batch_size must be an integer >= 2.")
    if set(record_paths) != set(MODALITIES):
        raise ValueError(f"record_paths must contain exactly {sorted(MODALITIES)}")

    graph_file = Path(graph_path)
    if not graph_file.is_file():
        raise FileNotFoundError(graph_file)
    graph = BioKnowledgeGraph.from_json(graph_file.read_text(encoding="utf-8"))

    records: dict[tuple[str, str], SequenceRecord | BioTextRecord] = {}
    record_counts: dict[str, int] = {}
    record_split_counts: dict[str, Counter] = {}
    for modality in MODALITIES:
        counts = Counter()
        for line_number, row in _jsonl(record_paths[modality]):
            try:
                if modality == "text":
                    record = BioTextRecord.from_dict(row)
                else:
                    record = SequenceRecord.from_dict(row)
                    if record.modality.value != modality:
                        raise ValueError(f"record modality {record.modality.value!r} != {modality!r}")
                if record.split not in SPLITS:
                    raise ValueError(f"record split must be one of {SPLITS}")
                key = (modality, record.record_id)
                if key in records:
                    raise ValueError(f"duplicate record_id {record.record_id!r}")
                records[key] = record
                counts[record.split] += 1
            except Exception as exc:
                raise ValueError(f"{record_paths[modality]}:{line_number}: {exc}") from exc
        record_counts[modality] = sum(counts.values())
        record_split_counts[modality] = counts

    bindings: dict[tuple[str, str], set[str]] = defaultdict(set)
    for line_number, row in _jsonl(bindings_path):
        try:
            binding = ModalityEntityBinding(
                record_id=row["record_id"], modality=row["modality"],
                entity_id=row["entity_id"], split=row.get("split"),
            )
            key = (binding.modality.value, binding.record_id)
            if key not in records:
                raise ValueError(f"binding does not resolve to canonical record {key}")
            if binding.entity_id not in graph.entities:
                raise ValueError(f"binding references unknown graph entity {binding.entity_id!r}")
            if binding.split is not None and binding.split != records[key].split:
                raise ValueError(f"binding split conflicts with canonical record {key}")
            bindings[key].add(binding.entity_id)
        except Exception as exc:
            raise ValueError(f"{bindings_path}:{line_number}: {exc}") from exc

    findings: list[dict[str, str]] = []

    def finding(code: str, severity: str, message: str) -> None:
        findings.append({"code": code, "severity": severity, "message": message})

    group_counts = {f"{a}_to_{b}": Counter() for a in MODALITIES for b in MODALITIES if a != b}
    modality_pair_ids: dict[str, set[tuple[str, str]]] = defaultdict(set)
    used_records: dict[tuple[str, str], str] = {}
    seen_examples: set[str] = set()
    seen_pairs: set[tuple[str, str, str, str, str]] = set()
    modality_participation = Counter()
    split_counts = Counter()
    evidence_reference_count = 0
    examples_with_missing_evidence = 0
    invalid_examples = 0
    alignment_rows = 0

    for line_number, row in _jsonl(alignment_path):
        alignment_rows += 1
        try:
            example_id = row.get("example_id")
            split = row.get("split")
            pair = row.get("pair")
            if not isinstance(example_id, str) or not example_id.strip():
                raise ValueError("example_id must be a non-empty string")
            if example_id in seen_examples:
                raise ValueError(f"duplicate example_id {example_id!r}")
            seen_examples.add(example_id)
            if split not in SPLITS or not isinstance(pair, dict):
                raise ValueError("example requires a valid split and pair object")

            sm, tm = pair.get("source_modality"), pair.get("target_modality")
            sr, tr = pair.get("source_record_id"), pair.get("target_record_id")
            se, te = pair.get("source_entity_id"), pair.get("target_entity_id")
            rid = pair.get("relation_id")
            if sm not in MODALITIES or tm not in MODALITIES or sm == tm:
                raise ValueError("pair must connect two different supported modalities")
            if not all(isinstance(v, str) and v.strip() for v in (sr, tr, se, te, rid)):
                raise ValueError("pair endpoint IDs and relation_id must be non-empty strings")
            sk, tk = (sm, sr), (tm, tr)
            if sk not in records or tk not in records:
                raise ValueError("pair references a missing canonical record")
            if records[sk].split != split or records[tk].split != split:
                raise ValueError("pair split differs from one or both canonical record splits")
            for key in (sk, tk):
                previous = used_records.setdefault(key, split)
                if previous != split:
                    raise ValueError(f"record {key} appears in multiple alignment splits")
            if se not in bindings.get(sk, set()) or te not in bindings.get(tk, set()):
                raise ValueError("pair endpoint entity does not match an explicit record binding")

            relation = graph.relations.get(rid)
            if relation is None:
                raise ValueError(f"unknown graph relation {rid!r}")
            if relation.source_id != se or relation.target_id != te:
                raise ValueError("pair entity endpoints do not match directed graph relation")
            expected_evidence = sorted(
                (json.dumps(asdict(item), sort_keys=True, ensure_ascii=False) for item in relation.evidence)
            )
            actual_evidence = pair.get("evidence")
            if not isinstance(actual_evidence, list) or not actual_evidence:
                examples_with_missing_evidence += 1
                raise ValueError("pair has no evidence references")
            actual_normalized = sorted(
                json.dumps(item, sort_keys=True, ensure_ascii=False)
                for item in actual_evidence if isinstance(item, dict)
            )
            if actual_normalized != expected_evidence:
                raise ValueError("pair evidence differs from the source graph relation")
            evidence_reference_count += len(actual_evidence)

            identity = (rid, sm, sr, tm, tr)
            if identity in seen_pairs:
                raise ValueError("duplicate directed relation/record pair")
            seen_pairs.add(identity)
            group = f"{sm}_to_{tm}"
            group_counts[group][split] += 1
            modality_pair_ids[group].add((sr, tr))
            modality_participation[sm] += 1
            modality_participation[tm] += 1
            split_counts[split] += 1
        except Exception as exc:
            invalid_examples += 1
            finding("invalid_alignment_example", "blocker", f"line {line_number}: {exc}")

    for modality in MODALITIES:
        if modality_participation[modality] == 0:
            finding("modality_without_alignment", "blocker",
                    f"No materialized alignment example contains modality {modality}.")
        elif not any(
            group_counts[group]["train"] > 0
            for group in group_counts if group.startswith(modality + "_to_")
        ) and not any(
            group_counts[group]["train"] > 0
            for group in group_counts if group.endswith("_to_" + modality)
        ):
            finding("modality_missing_train_alignment", "blocker",
                    f"Modality {modality} has no training alignment examples.")

    group_report: dict[str, Any] = {}
    trainable_groups = 0
    singleton_groups = []
    for group, counts in sorted(group_counts.items()):
        total = sum(counts.values())
        if total == 0:
            continue
        train_count = counts["train"]
        trainable = train_count >= 2
        if trainable:
            trainable_groups += 1
        else:
            singleton_groups.append(group)
            finding("insufficient_train_pairs", "blocker",
                    f"{group} has {train_count} training pair(s); InfoNCE requires at least 2.")
        group_report[group] = {
            "total": total,
            "split_counts": {split: counts[split] for split in SPLITS},
            "unique_record_pair_count": len(modality_pair_ids[group]),
            "trainable_for_infonce": trainable,
            "estimated_train_batches": (
                (train_count + batch_size - 1) // batch_size if train_count >= 2 else 0
            ),
            "validation_available": counts["validation"] > 0,
            "test_available": counts["test"] > 0,
        }

    if split_counts["train"] == 0:
        finding("missing_train_split", "blocker", "No training alignment examples were found.")
    if split_counts["validation"] == 0:
        finding("missing_validation_split", "warning", "No validation alignment examples were found.")
    if split_counts["test"] == 0:
        finding("missing_test_split", "warning", "No test alignment examples were found.")
    if not group_report:
        finding("no_alignment_pairs", "blocker", "No valid directed modality-pair groups were found.")

    bound_counts = Counter(key[0] for key in bindings)
    modalities_report = {
        modality: {
            "records": record_counts[modality],
            "bound_records": bound_counts[modality],
            "unbound_records": record_counts[modality] - bound_counts[modality],
            "record_split_counts": {split: record_split_counts[modality][split] for split in SPLITS},
            "alignment_endpoint_occurrences": modality_participation[modality],
        }
        for modality in MODALITIES
    }
    blockers = sum(item["severity"] == "blocker" for item in findings)
    warnings = sum(item["severity"] == "warning" for item in findings)
    return {
        "schema_version": "1.0",
        "status": "structurally_ready_for_contrastive_smoke_test" if blockers == 0
                  else "blocked",
        "scope": {
            "structural_readiness_only": True,
            "scientific_validity_verified": False,
            "model_checkpoint_compatibility_verified": False,
            "gpu_training_verified": False,
        },
        "inputs": {
            "alignment_path": str(alignment_path),
            "graph_path": str(graph_file),
            "bindings_path": str(bindings_path),
            "batch_size": batch_size,
        },
        "records": modalities_report,
        "alignment": {
            "rows": alignment_rows,
            "valid_rows": alignment_rows - invalid_examples,
            "invalid_rows": invalid_examples,
            "split_counts": {split: split_counts[split] for split in SPLITS},
            "directed_modality_pair_groups": group_report,
            "trainable_group_count": trainable_groups,
            "singleton_or_empty_train_groups": singleton_groups,
            "evidence_reference_count": evidence_reference_count,
            "examples_with_missing_evidence": examples_with_missing_evidence,
        },
        "findings": findings,
        "summary": {"blocker_count": blockers, "warning_count": warnings},
        "policy": [
            "All source files are read-only; only the caller may write the returned report.",
            "No biological identity is inferred from names, sequences, or row order.",
            "Only explicit record-to-entity bindings and graph relations are accepted.",
            "A directed modality-pair training group needs at least two training examples for InfoNCE.",
            "Structural readiness does not establish biological correctness, checkpoint compatibility, or GPU feasibility.",
        ],
    }
