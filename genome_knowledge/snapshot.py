from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

from .graph import BioKnowledgeGraph
from .validation import validate_graph_integrity


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


@dataclass(frozen=True)
class SnapshotExportResult:
    snapshot_id: str
    output_dir: str
    graph_sha256: str
    entity_count: int
    relation_count: int
    audit_included: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "output_dir": self.output_dir,
            "graph_sha256": self.graph_sha256,
            "entity_count": self.entity_count,
            "relation_count": self.relation_count,
            "audit_included": self.audit_included,
        }


def export_graph_snapshot(
    graph: BioKnowledgeGraph,
    output_dir: str | Path,
    metadata: Mapping[str, Any] | None = None,
    audit_manifest: Mapping[str, Any] | None = None,
) -> SnapshotExportResult:
    """Write a deterministic graph snapshot and integrity manifest.

    No wall-clock timestamp is injected. Identical graph, metadata, and audit
    inputs therefore produce the same snapshot ID and file contents.
    """
    if not isinstance(graph, BioKnowledgeGraph):
        raise TypeError("graph must be a BioKnowledgeGraph.")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping when provided.")
    if audit_manifest is not None:
        report = validate_graph_integrity(graph, audit_manifest)
        if not report.valid:
            raise ValueError(
                f"Cannot snapshot an invalid graph/audit pair: {report.error_count} integrity error(s)."
            )

    metadata_value = dict(metadata or {})
    metadata_json = _canonical_json(metadata_value)
    graph_bytes = (graph.to_json() + "\n").encode("utf-8")
    graph_hash = _sha256(graph_bytes)
    audit_bytes = None
    if audit_manifest is not None:
        audit_bytes = (json.dumps(
            audit_manifest, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False
        ) + "\n").encode("utf-8")

    manifest_core: dict[str, Any] = {
        "schema_version": "1.0",
        "snapshot_format": "genomeai-knowledge-graph",
        "graph_file": "graph.json",
        "graph_schema_version": "1.0",
        "graph_sha256": graph_hash,
        "entity_count": len(graph.entities),
        "relation_count": len(graph.relations),
        "metadata": json.loads(metadata_json),
    }
    if audit_bytes is not None:
        manifest_core["audit_file"] = "audit.json"
        manifest_core["audit_sha256"] = _sha256(audit_bytes)
    snapshot_id = _sha256(_canonical_json(manifest_core).encode("utf-8"))
    manifest = {**manifest_core, "snapshot_id": snapshot_id}

    destination = Path(output_dir)
    _atomic_write(destination / "graph.json", graph_bytes)
    if audit_bytes is not None:
        _atomic_write(destination / "audit.json", audit_bytes)
    elif (destination / "audit.json").exists():
        # Do not let a stale audit be mistaken for part of this snapshot.
        (destination / "audit.json").unlink()
    _atomic_write(
        destination / "manifest.json",
        (json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"),
    )
    return SnapshotExportResult(
        snapshot_id=snapshot_id,
        output_dir=str(destination),
        graph_sha256=graph_hash,
        entity_count=len(graph.entities),
        relation_count=len(graph.relations),
        audit_included=audit_bytes is not None,
    )


def verify_graph_snapshot(snapshot_dir: str | Path) -> dict[str, Any]:
    """Verify snapshot hashes, manifest identity, graph counts, and graph invariants."""
    directory = Path(snapshot_dir)
    findings: list[str] = []
    try:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("manifest root must be an object")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        return {"valid": False, "snapshot_id": None, "findings": [f"manifest_unreadable: {exc}"]}

    snapshot_id = manifest.get("snapshot_id")
    core = {key: value for key, value in manifest.items() if key != "snapshot_id"}
    try:
        expected_id = _sha256(_canonical_json(core).encode("utf-8"))
        if snapshot_id != expected_id:
            findings.append("snapshot_id_mismatch")
    except (TypeError, ValueError):
        findings.append("manifest_not_canonical_json")

    if manifest.get("schema_version") != "1.0" or manifest.get("snapshot_format") != "genomeai-knowledge-graph":
        findings.append("unsupported_snapshot_manifest")

    graph_path = directory / "graph.json"
    graph = None
    try:
        graph_bytes = graph_path.read_bytes()
        if _sha256(graph_bytes) != manifest.get("graph_sha256"):
            findings.append("graph_sha256_mismatch")
        graph = BioKnowledgeGraph.from_json(graph_bytes.decode("utf-8"))
        if len(graph.entities) != manifest.get("entity_count"):
            findings.append("entity_count_mismatch")
        if len(graph.relations) != manifest.get("relation_count"):
            findings.append("relation_count_mismatch")
        report = validate_graph_integrity(graph)
        if not report.valid:
            findings.append("graph_integrity_invalid")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError) as exc:
        findings.append(f"graph_unreadable: {exc}")

    audit_file = manifest.get("audit_file")
    if audit_file is not None:
        if audit_file != "audit.json":
            findings.append("unsupported_audit_filename")
        else:
            try:
                audit_bytes = (directory / audit_file).read_bytes()
                if _sha256(audit_bytes) != manifest.get("audit_sha256"):
                    findings.append("audit_sha256_mismatch")
                audit = json.loads(audit_bytes.decode("utf-8"))
                if graph is not None and validate_graph_integrity(graph, audit).valid is False:
                    findings.append("audit_integrity_invalid")
            except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
                findings.append("audit_unreadable")
    elif manifest.get("audit_sha256") is not None:
        findings.append("audit_hash_without_file")

    return {
        "valid": not findings,
        "snapshot_id": snapshot_id,
        "entity_count": manifest.get("entity_count"),
        "relation_count": manifest.get("relation_count"),
        "findings": sorted(set(findings)),
    }
