
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


# ------------------------------------------------------------
# Project imports
# ------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from genome_models.dna.config import DNAConfig, DNATrainingConfig
from genome_models.dna.dataset import (
    DNAKmerTokenizer,
    DNAMaskedDataset,
    create_dna_dataloader,
)
from genome_models.dna.model import DNATransformer


# ------------------------------------------------------------
# Arguments
# ------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate GenomeGPT DNA MLM checkpoints."
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/dna/best.pt",
        help="Path to best.pt, latest.pt, or another checkpoint.",
    )

    parser.add_argument(
        "--split",
        choices=("validation", "test", "both"),
        default="validation",
        help="Dataset split to evaluate.",
    )

    parser.add_argument(
        "--validation-path",
        type=str,
        default=None,
        help="Override validation JSONL path.",
    )

    parser.add_argument(
        "--test-path",
        type=str,
        default=None,
        help="Override test JSONL path.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
    )

    parser.add_argument(
        "--precision",
        choices=("auto", "bf16", "fp16", "fp32"),
        default="auto",
    )

    parser.add_argument(
        "--output-json",
        type=str,
        default="data/reports/dna_mlm_evaluation.json",
    )

    parser.add_argument(
        "--output-md",
        type=str,
        default="data/reports/dna_mlm_evaluation.md",
    )

    return parser.parse_args()


# ------------------------------------------------------------
# Reproducibility
# ------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------
# Path utilities
# ------------------------------------------------------------

def resolve_path(path: str | Path) -> Path:
    path = Path(path)

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


# ------------------------------------------------------------
# Device and precision
# ------------------------------------------------------------

def get_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available."
            )

        return torch.device("cuda")

    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )


def select_precision(
    requested: str,
    device: torch.device,
) -> torch.dtype | None:

    if device.type != "cuda" or requested == "fp32":
        return None

    bf16_supported = torch.cuda.is_bf16_supported()

    if requested == "bf16":
        if not bf16_supported:
            raise RuntimeError(
                "BF16 was requested but is not supported."
            )
        return torch.bfloat16

    if requested == "fp16":
        return torch.float16

    # auto
    if bf16_supported:
        return torch.bfloat16

    return torch.float16


# ------------------------------------------------------------
# Checkpoint loading
# ------------------------------------------------------------

def load_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[dict[str, Any], DNATransformer, DNAConfig]:

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    print(f"Loading checkpoint: {checkpoint_path}")

    # Load onto CPU first to avoid unnecessary GPU memory usage.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    required_keys = (
        "model_config",
        "model_state_dict",
    )

    for key in required_keys:
        if key not in checkpoint:
            raise KeyError(
                f"Checkpoint is missing required key: {key}"
            )

    model_config = DNAConfig.from_dict(
        checkpoint["model_config"]
    )

    model = DNATransformer(
        model_config
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True,
    )

    model.to(device)
    model.eval()

    return checkpoint, model, model_config


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

def calculate_metrics(
    total_loss: float,
    correct_top1: int,
    correct_top5: int,
    total_targets: int,
    total_windows: int,
    total_batches: int,
    skipped_batches: int,
    vocab_size: int,
) -> dict[str, Any]:

    if total_targets <= 0:
        raise RuntimeError(
            "Evaluation produced zero valid MLM targets."
        )

    mean_loss = total_loss / total_targets

    # Perplexity = exp(cross entropy).
    perplexity = math.exp(mean_loss)

    ordinary_vocab_size = vocab_size - 5

    random_baseline_loss = math.log(
        ordinary_vocab_size
    )

    random_baseline_perplexity = float(
        ordinary_vocab_size
    )

    return {
        "loss": mean_loss,
        "perplexity": perplexity,
        "masked_kmer_accuracy": (
            correct_top1 / total_targets
        ),
        "top5_accuracy": (
            correct_top5 / total_targets
        ),
        "correct_top1": correct_top1,
        "correct_top5": correct_top5,
        "target_tokens": total_targets,
        "windows": total_windows,
        "batches": total_batches,
        "skipped_batches": skipped_batches,
        "ordinary_vocab_size": ordinary_vocab_size,
        "random_baseline_loss": random_baseline_loss,
        "random_baseline_perplexity": (
            random_baseline_perplexity
        ),
        "loss_improvement_vs_random": (
            random_baseline_loss - mean_loss
        ),
    }


# ------------------------------------------------------------
# Evaluation loop
# ------------------------------------------------------------

@torch.inference_mode()
def evaluate(
    model: DNATransformer,
    dataloader: DataLoader,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
) -> dict[str, Any]:

    model.eval()

    total_loss = 0.0
    total_targets = 0

    correct_top1 = 0
    correct_top5 = 0

    total_windows = 0
    total_batches = 0
    skipped_batches = 0

    vocab_size = model.config.vocab_size

    for batch_index, batch in enumerate(dataloader, start=1):

        input_ids = batch["input_ids"].to(
            device,
            non_blocking=True,
        )

        attention_mask = batch["attention_mask"].to(
            device,
            non_blocking=True,
        )

        labels = batch["labels"].to(
            device,
            non_blocking=True,
        )

        total_windows += input_ids.size(0)

        target_mask = labels.ne(-100)

        target_count = int(
            target_mask.sum().item()
        )

        if target_count == 0:
            skipped_batches += 1
            continue

        if autocast_dtype is not None:
            autocast_context = torch.autocast(
                device_type=device.type,
                dtype=autocast_dtype,
            )
        else:
            autocast_context = nullcontext()

        with autocast_context:
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

            logits = outputs["logits"]

        # Calculate loss in FP32 for more stable metric accumulation.
        selected_logits = logits[target_mask].float()
        selected_labels = labels[target_mask]

        batch_loss_sum = F.cross_entropy(
            selected_logits,
            selected_labels,
            reduction="sum",
        )

        if not torch.isfinite(batch_loss_sum):
            skipped_batches += 1
            continue

        total_loss += batch_loss_sum.item()

        # Top-1 and Top-5 accuracy.
        top5_predictions = selected_logits.topk(
            k=min(5, vocab_size),
            dim=-1,
        ).indices

        correct = top5_predictions.eq(
            selected_labels.unsqueeze(-1)
        )

        correct_top1 += int(
            correct[:, 0].sum().item()
        )

        correct_top5 += int(
            correct.any(dim=-1).sum().item()
        )

        total_targets += target_count
        total_batches += 1

        if batch_index % 500 == 0:
            print(
                f"  Evaluated {batch_index:,}/"
                f"{len(dataloader):,} batches"
            )

    return calculate_metrics(
        total_loss=total_loss,
        correct_top1=correct_top1,
        correct_top5=correct_top5,
        total_targets=total_targets,
        total_windows=total_windows,
        total_batches=total_batches,
        skipped_batches=skipped_batches,
        vocab_size=vocab_size,
    )


# ------------------------------------------------------------
# Dataset and DataLoader
# ------------------------------------------------------------

def evaluate_split(
    split_name: str,
    jsonl_path: Path,
    model: DNATransformer,
    model_config: DNAConfig,
    train_config: DNATrainingConfig,
    device: torch.device,
    autocast_dtype: torch.dtype | None,
    batch_size: int,
) -> dict[str, Any]:

    if not jsonl_path.is_file():
        raise FileNotFoundError(
            f"{split_name} dataset not found: {jsonl_path}"
        )

    # Fixed masking seed:
    # validation = training seed + 1
    # test       = training seed + 2
    split_seed = (
        train_config.seed + 1
        if split_name == "validation"
        else train_config.seed + 2
    )

    tokenizer = DNAKmerTokenizer(
        k=model_config.kmer_size,
        stride=model_config.stride,
    )

    if tokenizer.vocab_size != model_config.vocab_size:
        raise ValueError(
            "Tokenizer vocabulary does not match model vocabulary."
        )

    dataset = DNAMaskedDataset(
        jsonl_path=jsonl_path,
        tokenizer=tokenizer,
        max_length=train_config.max_length,
        mask_probability=train_config.mask_probability,
        mean_span_length=train_config.mean_span_length,
        overlap_guard=True,
        min_window_tokens=train_config.min_window_tokens,
        seed=split_seed,
    )

    # Explicitly fix epoch for deterministic masking.
    dataset.set_epoch(0)

    dataloader = create_dna_dataloader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        seed=split_seed,
    )

    print()
    print("-" * 65)
    print(f"Evaluating: {split_name.upper()}")
    print("-" * 65)
    print(f"Dataset: {jsonl_path}")
    print(f"Windows: {len(dataset):,}")
    print(f"Masking seed: {split_seed}")
    print("Masking epoch: 0")
    print(f"Batch size: {batch_size}")

    try:
        metrics = evaluate(
            model=model,
            dataloader=dataloader,
            device=device,
            autocast_dtype=autocast_dtype,
        )
    finally:
        dataset.close()

    return {
        "split": split_name,
        "dataset_path": str(jsonl_path),
        "masking_seed": split_seed,
        "masking_epoch": 0,
        **metrics,
    }


# ------------------------------------------------------------
# Report generation
# ------------------------------------------------------------

def write_json_report(
    report: dict[str, Any],
    output_path: Path,
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )


def format_percentage(value: float) -> str:
    return f"{value * 100:.4f}%"


def build_markdown_report(
    report: dict[str, Any],
) -> str:

    lines = [
        "# GenomeGPT DNA MLM Evaluation Report",
        "",
        f"- Evaluation time: {report['evaluated_at_utc']}",
        f"- Checkpoint: `{report['checkpoint']['path']}`",
        f"- Optimizer step: {report['checkpoint']['step']}",
        f"- Device: {report['runtime']['device']}",
        f"- Precision: {report['runtime']['precision']}",
        f"- Model parameters: {report['model']['parameters']:,}",
        "",
        "## Model configuration",
        "",
        "| Parameter | Value |",
        "|---|---:|",
    ]

    for key in (
        "vocab_size",
        "kmer_size",
        "stride",
        "max_length",
        "d_model",
        "num_layers",
        "num_heads",
        "dim_feedforward",
    ):
        lines.append(
            f"| {key} | {report['model']['config'][key]} |"
        )

    lines.extend([
        "",
        "## Evaluation results",
        "",
        "| Metric | " + " | ".join(
            split.upper()
            for split in report["results"]
        ) + " |",
        "|---|" + "---:|" * len(report["results"]),
    ])

    metric_rows = [
        ("MLM Loss", "loss", "{:.6f}"),
        ("Perplexity", "perplexity", "{:.4f}"),
        ("Masked K-mer Accuracy", "masked_kmer_accuracy", None),
        ("Top-5 Accuracy", "top5_accuracy", None),
        ("Target tokens", "target_tokens", "{:,}"),
        ("Windows", "windows", "{:,}"),
        ("Skipped batches", "skipped_batches", "{:,}"),
        ("Random baseline loss", "random_baseline_loss", "{:.6f}"),
        (
            "Loss improvement vs random",
            "loss_improvement_vs_random",
            "{:.6f}",
        ),
    ]

    for label, key, number_format in metric_rows:
        values = []

        for metrics in report["results"].values():
            value = metrics[key]

            if key in (
                "masked_kmer_accuracy",
                "top5_accuracy",
            ):
                formatted = format_percentage(value)
            elif number_format is not None:
                formatted = number_format.format(value)
            else:
                formatted = str(value)

            values.append(formatted)

        lines.append(
            f"| {label} | " + " | ".join(values) + " |"
        )

    lines.extend([
        "",
        "## Evaluation methodology",
        "",
        "- Bidirectional DNA Transformer Encoder.",
        "- Masked Language Modeling (MLM).",
        "- Only labels other than -100 contribute to metrics.",
        "- Cross entropy is accumulated as a sum and divided by the",
        "  total number of valid target tokens.",
        "- Top-1 and Top-5 accuracy are calculated only on MLM targets.",
        "- Validation and test masking use fixed independent seeds.",
        "- Masking epoch is fixed to 0.",
        "- Perplexity is calculated as `exp(MLM Loss)`.",
        "- Random baseline assumes a uniform distribution over ordinary",
        "  DNA k-mers.",
        "",
        "## Interpretation notes",
        "",
        "Perplexity and accuracy describe masked k-mer prediction.",
        "They do not directly measure gene function prediction,",
        "biological understanding, or downstream task performance.",
        "",
    ])

    return "\n".join(lines)


def write_markdown_report(
    report: dict[str, Any],
    output_path: Path,
) -> None:

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    markdown = build_markdown_report(report)

    output_path.write_text(
        markdown,
        encoding="utf-8",
    )


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main() -> int:

    args = parse_args()

    if args.batch_size <= 0:
        raise ValueError(
            "--batch-size must be greater than zero."
        )

    checkpoint_path = resolve_path(
        args.checkpoint
    )

    output_json = resolve_path(
        args.output_json
    )

    output_md = resolve_path(
        args.output_md
    )

    device = get_device(args.device)

    autocast_dtype = select_precision(
        args.precision,
        device,
    )

    set_seed(42)

    print("=" * 65)
    print("GenomeGPT DNA MLM Evaluation")
    print("=" * 65)

    print(f"Device: {device}")

    if device.type == "cuda":
        print(
            f"GPU: {torch.cuda.get_device_name(device)}"
        )

    print(
        "Precision: "
        f"{autocast_dtype if autocast_dtype else 'FP32'}"
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    checkpoint, model, model_config = load_checkpoint(
        checkpoint_path,
        device,
    )

    train_config_data = checkpoint.get(
        "train_config",
        {},
    )

    train_config = DNATrainingConfig.from_dict(
        train_config_data
    )

    print(
        f"Checkpoint step: {checkpoint.get('step', 'unknown')}"
    )

    print(
        f"Best validation loss in checkpoint: "
        f"{checkpoint.get('best_val_loss', 'unknown')}"
    )

    print(
        f"Model parameters: {model.count_parameters():,}"
    )

    # --------------------------------------------------------
    # Resolve dataset paths
    # --------------------------------------------------------

    validation_path = resolve_path(
        args.validation_path
        or train_config.validation_path
    )

    test_path = resolve_path(
        args.test_path
        or "data/processed/dna/test.jsonl"
    )

    split_paths = {}

    if args.split in ("validation", "both"):
        split_paths["validation"] = validation_path

    if args.split in ("test", "both"):
        split_paths["test"] = test_path

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    results = {}

    for split_name, dataset_path in split_paths.items():

        metrics = evaluate_split(
            split_name=split_name,
            jsonl_path=dataset_path,
            model=model,
            model_config=model_config,
            train_config=train_config,
            device=device,
            autocast_dtype=autocast_dtype,
            batch_size=args.batch_size,
        )

        results[split_name] = metrics

        print()
        print(f"[{split_name.upper()} RESULTS]")
        print(f"MLM Loss: {metrics['loss']:.6f}")
        print(f"Perplexity: {metrics['perplexity']:.4f}")
        print(
            "Masked K-mer Accuracy: "
            f"{format_percentage(metrics['masked_kmer_accuracy'])}"
        )
        print(
            f"Top-5 Accuracy: {format_percentage(metrics['top5_accuracy'])}"
        )
        print(
            f"Target tokens: {metrics['target_tokens']:,}"
        )
        print(
            f"Skipped batches: {metrics['skipped_batches']}"
        )

    # --------------------------------------------------------
    # Build report
    # --------------------------------------------------------

    report = {
        "report_version": "1.0",
        "project": "GenomeGPT",
        "task": "DNA Masked Language Modeling",
        "evaluated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "checkpoint": {
            "path": str(checkpoint_path),
            "step": int(checkpoint.get("step", 0)),
            "best_val_loss": checkpoint.get(
                "best_val_loss"
            ),
            "saved_at_utc": checkpoint.get(
                "saved_at_utc"
            ),
        },
        "runtime": {
            "device": str(device),
            "precision": (
                str(autocast_dtype)
                if autocast_dtype is not None
                else "float32"
            ),
            "batch_size": args.batch_size,
            "torch_version": torch.__version__,
        },
        "model": {
            "parameters": model.count_parameters(),
            "config": model_config.to_dict(),
        },
        "evaluation": {
            "method": "fixed deterministic MLM masking",
            "top_k": 5,
            "loss_aggregation": "token-weighted",
            "masking_epoch": 0,
            "mask_probability": train_config.mask_probability,
            "mean_span_length": train_config.mean_span_length,
            "overlap_guard": True,
        },
        "results": results,
    }

    # --------------------------------------------------------
    # Save reports
    # --------------------------------------------------------

    write_json_report(
        report,
        output_json,
    )

    write_markdown_report(
        report,
        output_md,
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    print()
    print("=" * 65)
    print("DNA MLM EVALUATION COMPLETE")
    print("=" * 65)

    print(f"JSON report: {output_json}")
    print(f"Markdown report: {output_md}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
