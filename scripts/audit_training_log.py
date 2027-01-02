"""Read-only audit for BioTextGPT JSONL training event logs."""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

KNOWN_EVENTS = {"train", "validation", "best_checkpoint_saved", "checkpoint_saved", "training_finished"}
LOSS_AGGREGATION = "arithmetic_mean_of_micro_batch_losses"


def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def summarize(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "min": None, "max": None, "last": None, "mean": None}
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "last": values[-1],
        "mean": sum(values) / len(values),
    }


def audit_training_log(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Training log not found: {path}")

    records = []
    issues = []
    warnings = []
    event_counts: Counter[str] = Counter()
    values = {
        "train": {"loss": [], "gradient_norm": [], "learning_rate": []},
        "validation": {"loss": [], "perplexity": []},
    }
    policies = set()
    modalities = set()
    timestamps = []
    previous_step = -1
    train_loss_count = 0
    train_gradient_count = 0

    with path.open("r", encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, 1):
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                issues.append({"line": line_number, "code": "invalid_json", "message": str(exc)})
                continue
            if not isinstance(record, dict):
                issues.append({"line": line_number, "code": "record_not_object", "message": "Each line must be a JSON object."})
                continue

            event = record.get("event")
            step = record.get("step")
            if not isinstance(event, str) or not event.strip():
                issues.append({"line": line_number, "code": "missing_event", "message": "event must be a non-empty string."})
                continue
            if not isinstance(step, int) or isinstance(step, bool) or step < 0:
                issues.append({"line": line_number, "code": "invalid_step", "message": "step must be a non-negative integer."})
                continue
            if step < previous_step:
                issues.append({"line": line_number, "code": "step_regression", "message": f"Step decreased from {previous_step} to {step}."})
            previous_step = max(previous_step, step)

            modality = record.get("modality")
            if isinstance(modality, str):
                modalities.add(modality)
            else:
                issues.append({"line": line_number, "code": "missing_modality", "message": "modality must be a string."})

            metrics = record.get("metrics", {})
            metadata = record.get("metadata", {})
            if not isinstance(metrics, dict):
                issues.append({"line": line_number, "code": "invalid_metrics", "message": "metrics must be an object."})
                metrics = {}
            if not isinstance(metadata, dict):
                issues.append({"line": line_number, "code": "invalid_metadata", "message": "metadata must be an object."})
                metadata = {}

            timestamp = record.get("timestamp_utc")
            if isinstance(timestamp, str):
                try:
                    timestamps.append(datetime.fromisoformat(timestamp.replace("Z", "+00:00")))
                except ValueError:
                    warnings.append({"line": line_number, "code": "invalid_timestamp", "message": "timestamp_utc is not ISO-8601."})
            else:
                warnings.append({"line": line_number, "code": "missing_timestamp", "message": "timestamp_utc is absent."})

            event_counts[event] += 1
            if event not in KNOWN_EVENTS:
                warnings.append({"line": line_number, "code": "unknown_event", "message": f"Unrecognized event: {event}."})

            if event == "train":
                if "loss" in metrics:
                    train_loss_count += 1
                    if finite_number(metrics["loss"]):
                        values["train"]["loss"].append(float(metrics["loss"]))
                    else:
                        issues.append({"line": line_number, "code": "invalid_train_loss", "message": "train loss must be finite and numeric."})
                if "gradient_norm" in metrics:
                    if finite_number(metrics["gradient_norm"]) and metrics["gradient_norm"] >= 0:
                        train_gradient_count += 1
                        values["train"]["gradient_norm"].append(float(metrics["gradient_norm"]))
                    else:
                        issues.append({"line": line_number, "code": "invalid_gradient_norm", "message": "gradient_norm must be finite, numeric, and non-negative."})
                if "learning_rate" in metrics:
                    if finite_number(metrics["learning_rate"]) and metrics["learning_rate"] >= 0:
                        values["train"]["learning_rate"].append(float(metrics["learning_rate"]))
                    else:
                        issues.append({"line": line_number, "code": "invalid_learning_rate", "message": "learning_rate must be finite, numeric, and non-negative."})
                policy = metadata.get("loss_aggregation")
                policies.add(policy if isinstance(policy, str) else "missing_or_unversioned")
                for field in ("micro_batches", "optimizer_steps"):
                    count = metadata.get(field)
                    if count is not None and (
                        not isinstance(count, int) or isinstance(count, bool) or count < 1
                    ):
                        issues.append({"line": line_number, "code": f"invalid_{field}", "message": f"{field} must be a positive integer."})

            if event == "validation":
                for key in ("loss", "perplexity"):
                    if key not in metrics:
                        continue
                    value = metrics[key]
                    valid_range = value >= 0 if finite_number(value) else False
                    if key == "perplexity":
                        valid_range = valid_range and value > 0
                    if finite_number(value) and valid_range:
                        values["validation"][key].append(float(value))
                    else:
                        issues.append({"line": line_number, "code": f"invalid_validation_{key}", "message": f"{key} must be finite and in its valid range."})
                if "loss" not in metrics:
                    warnings.append({"line": line_number, "code": "validation_loss_missing", "message": "Validation event has no loss metric."})

            records.append(record)

    if not records:
        issues.append({"line": None, "code": "no_valid_records", "message": "No valid event records were found."})
    if train_loss_count == 0:
        warnings.append({"line": None, "code": "train_loss_unavailable", "message": "No train loss metrics were found."})

    if policies == {LOSS_AGGREGATION}:
        train_loss_status = "verified_micro_batch_mean"
    elif train_loss_count == 0:
        train_loss_status = "unavailable"
    else:
        train_loss_status = "unverified_legacy_or_mixed"
        warnings.append({
            "line": None,
            "code": "train_loss_not_comparable",
            "message": "At least one train event lacks corrected loss aggregation metadata. Treat historical train loss values as unverified and do not compare them with corrected mean-loss logs.",
        })
    if train_loss_count and train_gradient_count < train_loss_count:
        warnings.append({
            "line": None,
            "code": "gradient_norm_incomplete",
            "message": "Some train events have no gradient_norm; this is expected for logs written before PR #56.",
        })

    return {
        "schema_version": 1,
        "audit": "biotextgpt_training_log",
        "source": str(path),
        "records": len(records),
        "modalities": sorted(modalities),
        "event_counts": dict(sorted(event_counts.items())),
        "step_range": {
            "first": min((item["step"] for item in records), default=None),
            "last": max((item["step"] for item in records), default=None),
        },
        "timestamp_range_utc": {
            "first": min(timestamps).isoformat() if timestamps else None,
            "last": max(timestamps).isoformat() if timestamps else None,
        },
        "metrics": {
            event: {name: summarize(items) for name, items in groups.items()}
            for event, groups in values.items()
        },
        "train_loss_status": train_loss_status,
        "train_loss_policies": sorted(policies),
        "train_events_with_loss": train_loss_count,
        "train_events_with_gradient_norm": train_gradient_count,
        "issues": issues,
        "warnings": warnings,
        "status": "FAIL" if issues else ("WARN" if warnings else "PASS"),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# BioTextGPT Training Log Audit",
        "",
        f"- Status: {report['status']}",
        f"- Source: {report['source']}",
        f"- Valid records: {report['records']}",
        f"- Modalities: {', '.join(report['modalities']) or 'none'}",
        f"- Steps: {report['step_range']['first']} to {report['step_range']['last']}",
        f"- Train loss status: {report['train_loss_status']}",
        "",
        "## Event counts",
        "",
        "| Event | Count |",
        "|---|---:|",
    ]
    for event, count in report["event_counts"].items():
        lines.append(f"| {event} | {count} |")
    lines.extend(["", "## Metric summaries", ""])
    for event, metrics in report["metrics"].items():
        lines.extend([f"### {event.title()}", "", "| Metric | Count | Min | Max | Last | Mean |", "|---|---:|---:|---:|---:|---:|"])
        for name, item in metrics.items():
            lines.append(f"| {name} | {item['count']} | {item['min']} | {item['max']} | {item['last']} | {item['mean']} |")
        lines.append("")
    for title, key in (("Issues", "issues"), ("Warnings", "warnings")):
        lines.extend([f"## {title}", ""])
        if report[key]:
            for item in report[key]:
                lines.append(f"- {item['code']} (line {item['line']}): {item['message']}")
        else:
            lines.append("- None")
        lines.append("")
    lines.extend([
        "This audit checks log integrity and metric availability. It does not reconstruct optimizer updates or prove model quality.",
        "Unversioned historical train-loss values are not treated as reliable mean losses.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=Path("checkpoints/training_log.jsonl"))
    parser.add_argument("--output-json", type=Path, default=Path("reports/training_log_audit.json"))
    parser.add_argument("--output-markdown", type=Path, default=Path("reports/training_log_audit.md"))
    args = parser.parse_args()

    report = audit_training_log(args.log)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.output_markdown.write_text(render_markdown(report), encoding="utf-8")
    print(f"Training log audit: {report['status']}")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("JSON report:", args.output_json)
    print("Markdown report:", args.output_markdown)
    if report["status"] == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
