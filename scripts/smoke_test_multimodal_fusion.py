from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
import sys

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from genome_models.dna.config import DNAConfig
from genome_models.dna.dataset import DNAKmerTokenizer
from genome_models.dna.model import DNATransformer
from genome_models.rna.config import RNAConfig
from genome_models.rna.dataset import RNAKmerTokenizer
from genome_models.rna.model import RNATransformer
from genome_models.protein.config import ProteinConfig
from genome_models.protein.dataset import AminoAcidTokenizer
from genome_models.protein.model import ProteinTransformer
from genome_models.interfaces import (
    DNAEncoderAdapter,
    ProteinEncoderAdapter,
    RNAEncoderAdapter,
    TextEncoderAdapter,
)
from genomegpt.model import BioTextGPT
from genome_training.pretraining import (
    MultimodalPretrainingConfig,
    run_multimodal_pretraining,
)

MODALITIES = ("dna", "rna", "protein", "text")
EXPECTED_PAIR_GROUPS = {"dna_to_rna", "rna_to_protein", "rna_to_text"}


class TextTokenizerAdapter:
    def __init__(self, tokenizer: Tokenizer, pad_token_id: int):
        self.tokenizer = tokenizer
        self.PAD_ID = int(pad_token_id)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text).ids


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run a small real-data pairwise cross-modal fusion smoke test. "
            "All encoder weights are randomly initialized; this is not a quality benchmark."
        )
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(r"E:\GenomeAIData\06_fusion_training_stopfilter_20270102"),
    )
    parser.add_argument(
        "--text-tokenizer",
        type=Path,
        default=Path("tokenizer/tokenizer.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--pairs-per-group", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--fusion-dim", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def write_alignment_subset(source: Path, destination: Path, pairs_per_group: int):
    counts: dict[tuple[str, str], int] = defaultdict(int)
    rows: list[dict] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{source}:{line_number}: invalid JSON") from exc
            split = row.get("split")
            if split not in {"train", "validation"}:
                continue
            pair = row.get("pair")
            if not isinstance(pair, dict):
                raise ValueError(f"{source}:{line_number}: missing pair object")
            source_modality = pair.get("source_modality")
            target_modality = pair.get("target_modality")
            if source_modality not in MODALITIES or target_modality not in MODALITIES:
                raise ValueError(f"{source}:{line_number}: unsupported modality pair")
            key = (split, f"{source_modality}_to_{target_modality}")
            if counts[key] >= pairs_per_group:
                continue
            rows.append(row)
            counts[key] += 1

    for split in ("train", "validation"):
        observed = {
            pair_key
            for (observed_split, pair_key), count in counts.items()
            if observed_split == split and count >= 2
        }
        missing = EXPECTED_PAIR_GROUPS - observed
        if missing:
            raise ValueError(
                f"{split} alignment subset is missing pair groups or has fewer than "
                f"two examples: {sorted(missing)}"
            )

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")

    return {
        split: {
            key: count
            for (observed_split, key), count in sorted(counts.items())
            if observed_split == split
        }
        for split in ("train", "validation")
    }


def resolve_tokenizer_path(path: Path) -> Path:
    resolved = path if path.is_absolute() else ROOT / path
    if not resolved.is_file():
        raise FileNotFoundError(
            f"Text tokenizer JSON not found: {resolved}. "
            "Pass --text-tokenizer with the tokenizer used by the Text Encoder."
        )
    return resolved


def main() -> int:
    args = parse_args()
    if args.max_length < 8:
        raise ValueError("--max-length must be at least 8.")
    if args.pairs_per_group < 2 or args.batch_size < 2:
        raise ValueError("--pairs-per-group and --batch-size must both be >= 2.")
    if args.pairs_per_group != args.batch_size:
        raise ValueError(
            "For this first smoke test, --pairs-per-group must equal --batch-size "
            "so each modality-pair group is exercised in exactly one optimizer step."
        )
    if args.fusion_dim <= 0 or args.fusion_dim % 4 != 0:
        raise ValueError("--fusion-dim must be a positive multiple of 4.")

    data_root = args.data_root.resolve()
    input_paths = {
        "dna": data_root / "dna.jsonl",
        "rna": data_root / "rna.jsonl",
        "protein": data_root / "protein.jsonl",
        "text": data_root / "text.jsonl",
        "alignment": data_root / "alignment.jsonl",
    }
    missing = [str(path) for path in input_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing real fusion dataset files:\n" + "\n".join(missing))

    tokenizer_path = resolve_tokenizer_path(args.text_tokenizer)
    if args.output_dir is None:
        run_dir = Path(r"E:\GenomeAIData\08_fusion_smoke_runs") / datetime.now().strftime("%Y%m%d_%H%M%S")
    else:
        run_dir = args.output_dir.resolve()
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    subset_path = run_dir / "smoke_input" / "alignment.jsonl"
    pair_counts = write_alignment_subset(
        input_paths["alignment"], subset_path, args.pairs_per_group
    )
    train_steps = sum(
        math.ceil(count / args.batch_size)
        for count in pair_counts["train"].values()
    )
    if train_steps < len(EXPECTED_PAIR_GROUPS):
        raise ValueError("The smoke subset does not cover every modality pair in training.")

    text_tokenizer_raw = Tokenizer.from_file(str(tokenizer_path))
    pad_id = text_tokenizer_raw.token_to_id("[PAD]")
    if pad_id is None:
        text_tokenizer_raw.add_special_tokens(["[PAD]"])
        pad_id = text_tokenizer_raw.token_to_id("[PAD]")
    if pad_id is None:
        raise RuntimeError("Could not establish a [PAD] token for the Text tokenizer.")
    text_tokenizer = TextTokenizerAdapter(text_tokenizer_raw, pad_id)
    text_vocab_size = text_tokenizer_raw.get_vocab_size(with_added_tokens=True)

    dna_tokenizer = DNAKmerTokenizer(k=6, stride=1)
    rna_tokenizer = RNAKmerTokenizer(k=6, stride=1)
    protein_tokenizer = AminoAcidTokenizer()
    tokenizers = {
        "dna": dna_tokenizer,
        "rna": rna_tokenizer,
        "protein": protein_tokenizer,
        "text": text_tokenizer,
    }

    dna_model = DNATransformer(DNAConfig(max_length=args.max_length))
    rna_model = RNATransformer(RNAConfig(max_length=args.max_length))
    protein_model = ProteinTransformer(ProteinConfig(max_length=args.max_length))
    text_model = BioTextGPT(
        vocab_size=text_vocab_size,
        max_seq_len=args.max_length,
        d_model=512,
        n_layers=6,
        n_heads=8,
        dropout=0.1,
        tie_weights=True,
    )
    encoders = {
        "dna": DNAEncoderAdapter(dna_model, pad_token_id=dna_tokenizer.PAD_ID),
        "rna": RNAEncoderAdapter(rna_model, pad_token_id=rna_tokenizer.PAD_ID),
        "protein": ProteinEncoderAdapter(protein_model, pad_token_id=protein_tokenizer.PAD_ID),
        "text": TextEncoderAdapter(text_model, pad_token_id=text_tokenizer.PAD_ID),
    }

    input_dims = {"dna": 256, "rna": 256, "protein": 256, "text": 512}
    max_lengths = {modality: args.max_length for modality in MODALITIES}
    config = MultimodalPretrainingConfig(
        alignment_jsonl=str(subset_path),
        record_paths={modality: str(input_paths[modality]) for modality in MODALITIES},
        max_lengths=max_lengths,
        input_dims=input_dims,
        output_dir=str(run_dir),
        train_batch_size=args.batch_size,
        validation_batch_size=args.batch_size,
        grad_accumulation_steps=1,
        num_workers=0,
        pin_memory=(args.device != "cpu" and torch.cuda.is_available()),
        singleton_policy="error",
        projection_dim=128,
        fusion_dim=args.fusion_dim,
        fusion_num_layers=1,
        fusion_num_heads=4,
        fusion_dropout=0.1,
        learning_rate=1e-5,
        scheduler="constant",
        precision=args.precision,
        device=args.device,
        seed=args.seed,
        epochs=1,
        max_steps=train_steps,
    )

    if torch.cuda.is_available() and args.device != "cpu":
        torch.cuda.reset_peak_memory_stats()

    run = None
    try:
        run = run_multimodal_pretraining(
            config,
            encoders=encoders,
            tokenizers=tokenizers,
        )
        if len(run.history) != 1:
            raise RuntimeError("Expected exactly one completed smoke-test epoch.")
        metrics = run.history[0]
        for section in ("train", "validation"):
            if not math.isfinite(float(metrics[section]["loss"])):
                raise FloatingPointError(f"{section} loss is not finite.")
        if run.trainer.global_step != train_steps:
            raise RuntimeError(
                f"Expected {train_steps} optimizer steps, got {run.trainer.global_step}."
            )

        checkpoint_path = run_dir / "latest.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if checkpoint.get("fusion_state") is None:
            raise RuntimeError("Fusion weights were not written to the checkpoint.")

        peak_memory = (
            torch.cuda.max_memory_allocated()
            if run.trainer.device.type == "cuda"
            else None
        )
        report = {
            "status": "smoke_test_passed",
            "purpose": "real-data pairwise cross-modal fusion wiring and optimizer smoke test",
            "initialization": "all four encoders randomly initialized; no pretrained checkpoints loaded",
            "source_data_modified": False,
            "duplicate_content_policy": "accepted as a documented experimental limitation",
            "data_root": str(data_root),
            "tokenizer_path": str(tokenizer_path),
            "sampled_alignment_path": str(subset_path),
            "output_dir": str(run_dir),
            "sampled_pair_counts": pair_counts,
            "train_examples": len(run.train_dataset),
            "validation_examples": len(run.validation_dataset),
            "optimizer_steps": run.trainer.global_step,
            "device": str(run.trainer.device),
            "precision": run.trainer.precision,
            "max_length_tokens_per_modality": args.max_length,
            "native_input_dims": input_dims,
            "fusion": {
                "fusion_dim": args.fusion_dim,
                "num_layers": 1,
                "num_heads": 4,
                "dropout": 0.1,
                "mode": "pairwise cross-modal attention over each evidence-backed modality pair",
            },
            "train_metrics": metrics["train"],
            "validation_metrics": metrics["validation"],
            "peak_cuda_memory_allocated_bytes": peak_memory,
            "checkpoint": str(checkpoint_path),
            "checkpoint_bytes": checkpoint_path.stat().st_size,
        }
        report_path = run_dir / "smoke_report.json"
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"\nSMOKE TEST PASSED. Report: {report_path}")
    finally:
        if run is not None:
            run.train_dataset.close()
            run.validation_dataset.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
