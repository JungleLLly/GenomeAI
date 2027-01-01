"""Validate and summarize Train/Validation/Test text evaluation reports."""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("train", "validation", "test")
REPORT_FILES = {
    "train": "text_train_evaluation.json",
    "validation": "text_validation_evaluation.json",
    "test": "text_test_evaluation.json",
}
COMPATIBILITY_FIELDS = (
    "checkpoint",
    "checkpoint_global_step",
    "checkpoint_best_metric",
    "modality",
    "tokenizer_sha256",
    "device",
    "precision",
    "block_size",
    "window_policy",
)


def _corpus_path(report: dict) -> str:
    value = report.get("corpus") or report.get("test_corpus")
    if not isinstance(value, str) or not value:
        raise ValueError("Report is missing corpus/test_corpus path.")
    return value


def _dataset_from_report(report: dict) -> str:
    dataset = report.get("dataset")
    if dataset:
        return str(dataset)
    # Backward compatibility with schema v1 reports.
    stem = Path(_corpus_path(report).replace("\\", "/")).stem.lower()
    aliases = {"training": "train", "valid": "validation", "val": "validation", "testing": "test"}
    return aliases.get(stem, stem)


def _normalize_report(path: Path, expected_dataset: str) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {expected_dataset} evaluation report: {path}")
    report = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError(f"Report must contain a JSON object: {path}")

    actual_dataset = _dataset_from_report(report)
    if actual_dataset != expected_dataset:
        raise ValueError(
            f"{path.name} is expected to describe '{expected_dataset}', "
            f"but describes '{actual_dataset}'."
        )

    tokens = report.get("tokenized_corpus_tokens", report.get("tokenized_test_tokens"))
    targets = report.get("scored_next_token_targets")
    blocks = report.get("evaluation_blocks")
    loss = report.get("mean_cross_entropy_loss")
    perplexity = report.get("perplexity")
    if not isinstance(tokens, int) or tokens < 2:
        raise ValueError(f"{path.name}: tokenized corpus token count must be an integer >= 2.")
    if targets != tokens - 1:
        raise ValueError(
            f"{path.name}: scored_next_token_targets must equal tokenized_corpus_tokens "
            f"- 1 (every next-token target exactly once; expected {tokens - 1})."
        )
    if not isinstance(blocks, int) or blocks < 1:
        raise ValueError(f"{path.name}: evaluation_blocks must be a positive integer.")
    if not isinstance(loss, (int, float)) or not math.isfinite(loss) or loss < 0:
        raise ValueError(f"{path.name}: mean_cross_entropy_loss must be finite and non-negative.")
    if not isinstance(perplexity, (int, float)) or not math.isfinite(perplexity) or perplexity <= 0:
        raise ValueError(f"{path.name}: perplexity must be finite and positive.")

    normalized = dict(report)
    normalized["dataset"] = expected_dataset
    normalized["corpus"] = _corpus_path(report)
    normalized["tokenized_corpus_tokens"] = tokens
    normalized["scored_next_token_targets"] = targets
    return normalized


def build_summary(reports_dir: Path) -> dict:
    reports = {
        dataset: _normalize_report(reports_dir / REPORT_FILES[dataset], dataset)
        for dataset in DATASETS
    }

    reference = reports["train"]
    for dataset in ("validation", "test"):
        candidate = reports[dataset]
        for field in COMPATIBILITY_FIELDS:
            if reference.get(field) != candidate.get(field):
                raise ValueError(
                    f"Incompatible {field}: train={reference.get(field)!r}, "
                    f"{dataset}={candidate.get(field)!r}."
                )

    datasets = {}
    for name, report in reports.items():
        datasets[name] = {
            "corpus": report["corpus"],
            "tokenized_corpus_tokens": report["tokenized_corpus_tokens"],
            "scored_next_token_targets": report["scored_next_token_targets"],
            "evaluation_blocks": report["evaluation_blocks"],
            "mean_cross_entropy_loss": report["mean_cross_entropy_loss"],
            "perplexity": report["perplexity"],
        }

    train_loss = datasets["train"]["mean_cross_entropy_loss"]
    validation_loss = datasets["validation"]["mean_cross_entropy_loss"]
    test_loss = datasets["test"]["mean_cross_entropy_loss"]
    return {
        "schema_version": 1,
        "summary": "text_train_validation_test_baseline",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": reference["checkpoint"],
        "checkpoint_global_step": reference["checkpoint_global_step"],
        "checkpoint_best_metric": reference.get("checkpoint_best_metric"),
        "modality": reference["modality"],
        "tokenizer_sha256": reference["tokenizer_sha256"],
        "device": reference["device"],
        "precision": reference["precision"],
        "block_size": reference["block_size"],
        "window_policy": reference["window_policy"],
        "datasets": datasets,
        "generalization_gaps": {
            "validation_minus_train_loss": validation_loss - train_loss,
            "test_minus_train_loss": test_loss - train_loss,
            "test_minus_validation_loss": test_loss - validation_loss,
        },
    }


def render_markdown(summary: dict) -> str:
    rows = [
        "# BioTextGPT Text Evaluation Baseline",
        "",
        f"- Checkpoint: `{summary['checkpoint']}`",
        f"- Global step: {summary['checkpoint_global_step']}",
        f"- Modality: {summary['modality']}",
        f"- Tokenizer SHA256: `{summary['tokenizer_sha256']}`",
        f"- Device / precision: {summary['device']} / {summary['precision']}",
        f"- Block size: {summary['block_size']}",
        f"- Window policy: {summary['window_policy']}",
        "",
        "| Split | Tokens | Targets | Blocks | Mean CE loss | Perplexity |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name in DATASETS:
        item = summary["datasets"][name]
        rows.append(
            f"| {name.title()} | {item['tokenized_corpus_tokens']:,} "
            f"| {item['scored_next_token_targets']:,} | {item['evaluation_blocks']:,} "
            f"| {item['mean_cross_entropy_loss']:.6f} | {item['perplexity']:.6f} |"
        )
    gaps = summary["generalization_gaps"]
    rows.extend(
        [
            "",
            "## Generalization gaps",
            "",
            f"- Validation − Train loss: {gaps['validation_minus_train_loss']:.6f}",
            f"- Test − Train loss: {gaps['test_minus_train_loss']:.6f}",
            f"- Test − Validation loss: {gaps['test_minus_validation_loss']:.6f}",
            "",
            "All reports were checked for matching checkpoint, modality, tokenizer, device, "
            "precision, block size, and window policy. Each split must score exactly "
            "tokens − 1 next-token targets.",
            "",
        ]
    )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--output-json", type=Path, default=ROOT / "reports" / "text_evaluation_summary.json")
    parser.add_argument("--output-markdown", type=Path, default=ROOT / "reports" / "text_evaluation_summary.md")
    args = parser.parse_args()

    summary = build_summary(args.reports_dir)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    args.output_markdown.write_text(render_markdown(summary), encoding="utf-8")
    print("Text evaluation summary: PASS")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("JSON report:", args.output_json)
    print("Markdown report:", args.output_markdown)


if __name__ == "__main__":
    main()
