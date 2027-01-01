from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Mapping


def _json_safe(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


class TrainingEventLogger:
    """Append-only JSONL event logger with a consistent modality/step envelope."""

    def __init__(self, path: str | Path, modality: str, *, resume: bool = False):
        self.path = Path(path)
        self.modality = modality.strip().lower()
        if self.modality not in {"text", "dna", "rna", "protein"}:
            raise ValueError(f"Unsupported modality: {modality!r}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not resume:
            self.path.write_text("", encoding="utf-8")

    def log(
        self,
        event: str,
        *,
        step: int,
        metrics: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if not event.strip():
            raise ValueError("event must be non-empty.")
        if step < 0:
            raise ValueError("step cannot be negative.")
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "modality": self.modality,
            "event": event,
            "step": step,
            "metrics": _json_safe(dict(metrics or {})),
            "metadata": _json_safe(dict(metadata or {})),
        }
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
