from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import torch
import yaml
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
for candidate in (ROOT, ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from genome_models.dna.config import DNAConfig
from genome_models.dna.dataset import DNAKmerTokenizer
from genome_models.dna.model import DNATransformer
from genome_models.rna.config import RNAConfig
from genome_models.rna.dataset import RNAKmerTokenizer
from genome_models.rna.model import RNATransformer
from genome_models.protein.config import ProteinConfig
from genome_models.protein.dataset import AminoAcidTokenizer
from genome_models.protein.model import ProteinTransformer
from genome_models.interfaces import DNAEncoderAdapter, ProteinEncoderAdapter, RNAEncoderAdapter, TextEncoderAdapter
from genomegpt.model import BioTextGPT
from genome_training.checkpoint import CheckpointManager
from genome_training.pretraining import MultimodalPretrainingConfig, run_multimodal_pretraining

MODALITIES = ("dna", "rna", "protein", "text")

class TextTokenizerAdapter:
    def __init__(self, tokenizer: Tokenizer, pad_token_id: int):
        self.tokenizer = tokenizer
        self.PAD_ID = int(pad_token_id)
    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text).ids

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def load_sequence_checkpoint(modality: str, path: Path, config_cls: Any, model_cls: Any, device: torch.device):
    if not path.is_file():
        raise FileNotFoundError(f"{modality} checkpoint not found: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(payload, dict) or "model_config" not in payload or "model_state_dict" not in payload:
        raise ValueError(f"{modality} checkpoint must contain model_config and model_state_dict.")
    config = config_cls.from_dict(payload["model_config"])
    model = model_cls(config)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    if not all(torch.isfinite(p).all().item() for p in model.parameters()):
        raise FloatingPointError(f"{modality} checkpoint contains non-finite parameters.")
    model.to(device)
    info = {
        "path": str(path.resolve()), "sha256": sha256_file(path),
        "global_step": payload.get("global_step", payload.get("completed_step", payload.get("step", payload.get("training_state", {}).get("global_step") if isinstance(payload.get("training_state"), dict) else None))),
        "model_config": config.to_dict(), "strict_load": True,
    }
    del payload
    return model, config, info

def load_text_checkpoint(checkpoint_path: Path, config_path: Path, tokenizer_path: Path):
    for path in (checkpoint_path, config_path, tokenizer_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)
    pad_id = tokenizer.token_to_id("[PAD]")
    if pad_id is None:
        raise ValueError("Pretrained Text tokenizer has no [PAD]; refusing to mutate its vocabulary.")
    raw_config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_config, dict) or not isinstance(raw_config.get("model"), dict):
        raise ValueError("Text config must contain a model mapping.")
    model_config = dict(raw_config["model"])
    model_config["vocab_size"] = vocab_size
    if vocab_size != 100000:
        raise ValueError(f"Expected audited Text vocabulary size 100000, got {vocab_size}.")
    model = BioTextGPT(**model_config, gradient_checkpointing=False)
    manager = CheckpointManager(checkpoint_path.parent, modality="text")
    state, metadata = manager.load(
        checkpoint_path, model=model, device="cpu",
        expected_model_config=model_config, restore_rng=False, strict_model=True,
    )
    actual_hash = sha256_file(tokenizer_path)
    saved_hash = metadata.get("extra", {}).get("tokenizer_sha256")
    if not saved_hash or saved_hash != actual_hash:
        raise ValueError("Text tokenizer SHA-256 does not match checkpoint metadata.")
    if not all(torch.isfinite(p).all().item() for p in model.parameters()):
        raise FloatingPointError("Text checkpoint contains non-finite parameters.")
    info = {
        "path": str(checkpoint_path.resolve()), "sha256": sha256_file(checkpoint_path),
        "global_step": state.global_step, "model_config": model_config,
        "tokenizer_path": str(tokenizer_path.resolve()), "tokenizer_sha256": actual_hash,
        "tokenizer_vocab_size": vocab_size, "pad_token_id": pad_id, "strict_load": True,
    }
    return model, tokenizer, pad_id, info

def load_pretrained_components(args, device):
    dna, dna_cfg, dna_info = load_sequence_checkpoint("dna", args.dna_checkpoint, DNAConfig, DNATransformer, device)
    rna, rna_cfg, rna_info = load_sequence_checkpoint("rna", args.rna_checkpoint, RNAConfig, RNATransformer, device)
    protein, protein_cfg, protein_info = load_sequence_checkpoint("protein", args.protein_checkpoint, ProteinConfig, ProteinTransformer, device)
    text, text_raw, text_pad, text_info = load_text_checkpoint(args.text_checkpoint, args.text_config, args.text_tokenizer)
    text.to(device)

    dna_tok = DNAKmerTokenizer(k=dna_cfg.kmer_size, stride=dna_cfg.stride)
    rna_tok = RNAKmerTokenizer(k=rna_cfg.kmer_size, stride=rna_cfg.stride)
    protein_tok = AminoAcidTokenizer()
    if (dna_cfg.kmer_size, dna_cfg.stride) != (rna_cfg.kmer_size, rna_cfg.stride):
        raise ValueError("DNA and RNA pretrained K-mer settings differ.")
    if dna_tok.vocab_size != dna_cfg.vocab_size or rna_tok.vocab_size != rna_cfg.vocab_size:
        raise ValueError("DNA/RNA tokenizer vocabulary does not match checkpoint.")
    if dna_tok.encode("ACGTACGTACGT") != rna_tok.encode("ACGUACGUACGU"):
        raise ValueError("DNA/RNA normalized K-mer ID mappings differ.")
    if protein_tok.vocab_size != protein_cfg.vocab_size:
        raise ValueError("Protein tokenizer vocabulary does not match checkpoint.")

    dims = {"dna": dna_cfg.d_model, "rna": rna_cfg.d_model, "protein": protein_cfg.d_model, "text": text_info["model_config"]["d_model"]}
    if dims != {"dna": 1024, "rna": 256, "protein": 256, "text": 512}:
        raise ValueError(f"Pretrained hidden dimensions differ from audited baseline: {dims}")
    limits = {"dna": dna_cfg.max_length, "rna": rna_cfg.max_length, "protein": protein_cfg.max_length, "text": text_info["model_config"]["max_seq_len"]}
    lengths = {"dna": args.dna_max_length, "rna": args.rna_max_length, "protein": args.protein_max_length, "text": args.text_max_length}
    for modality, length in lengths.items():
        if length < 8 or length > limits[modality]:
            raise ValueError(f"{modality} max length {length} must be 8..{limits[modality]}.")

    encoders = {
        "dna": DNAEncoderAdapter(dna, pad_token_id=dna_tok.PAD_ID),
        "rna": RNAEncoderAdapter(rna, pad_token_id=rna_tok.PAD_ID),
        "protein": ProteinEncoderAdapter(protein, pad_token_id=protein_tok.PAD_ID),
        "text": TextEncoderAdapter(text, pad_token_id=text_pad),
    }
    tokenizers = {
        "dna": dna_tok, "rna": rna_tok, "protein": protein_tok,
        "text": TextTokenizerAdapter(text_raw, text_pad),
    }
    manifest = {
        "initialization": "strict_pretrained_checkpoint_load",
        "encoders": {"dna": dna_info, "rna": rna_info, "protein": protein_info, "text": text_info},
        "native_hidden_dimensions": dims, "requested_max_lengths": lengths,
        "dna_rna_kmer_mapping": "normalized T/U mapping verified",
        "random_encoder_fallback": False,
    }
    return encoders, tokenizers, dims, lengths, manifest

def parse_args():
    p = argparse.ArgumentParser(description="Train GenomeAI V3 pairwise fusion from strictly loaded pretrained encoders.")
    p.add_argument("--data-root", type=Path, default=Path(r"E:\GenomeAIData\06_fusion_training_stopfilter_20270102"))
    p.add_argument("--dna-checkpoint", type=Path, default=ROOT / "checkpoints/dna_10000step/best.pt")
    p.add_argument("--rna-checkpoint", type=Path, default=ROOT / "checkpoints/rna/best.pt")
    p.add_argument("--protein-checkpoint", type=Path, default=ROOT / "checkpoints/protein/best.pt")
    p.add_argument("--text-checkpoint", type=Path, default=ROOT / "checkpoints/best.pt")
    p.add_argument("--text-config", type=Path, default=ROOT / "configs/biotextgpt.yaml")
    p.add_argument("--text-tokenizer", type=Path, default=ROOT / "tokenizer/tokenizer.json")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--dna-max-length", type=int, default=256)
    p.add_argument("--rna-max-length", type=int, default=256)
    p.add_argument("--protein-max-length", type=int, default=256)
    p.add_argument("--text-max-length", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--validation-batch-size", type=int, default=2)
    p.add_argument("--grad-accumulation-steps", type=int, default=8)
    p.add_argument("--fusion-dim", type=int, default=128)
    p.add_argument("--fusion-layers", type=int, default=1)
    p.add_argument("--fusion-heads", type=int, default=4)
    p.add_argument("--projection-dim", type=int, default=128)
    p.add_argument("--learning-rate", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--max-steps", type=int, default=10000)
    p.add_argument("--save-every-steps", type=int, default=250)
    p.add_argument(
        "--log-every-batches", type=int, default=100,
        help="Print one progress summary every N train/validation batches; use 1 for detailed per-batch logs.",
    )
    p.add_argument("--scheduler", choices=("cosine", "linear", "constant"), default="cosine")
    p.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--unfreeze-encoders", action="store_true", help="Fine-tune all pretrained encoders; may exceed 8 GB VRAM.")
    return p.parse_args()

def main():
    args = parse_args()
    if min(args.batch_size, args.validation_batch_size) < 2:
        raise ValueError("Contrastive train and validation batch sizes must be >= 2.")
    if min(args.grad_accumulation_steps, args.epochs, args.max_steps, args.save_every_steps, args.log_every_batches) < 1:
        raise ValueError("Accumulation, epochs, max steps, save interval and log interval must be positive.")
    if args.fusion_dim < 1 or args.fusion_heads < 1 or args.fusion_dim % args.fusion_heads:
        raise ValueError("Fusion dimension must be divisible by a positive number of heads.")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    if device.type == "cuda" and args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 requested but unsupported by this CUDA device.")

    data_root = args.data_root.resolve()
    records = {name: data_root / f"{name}.jsonl" for name in MODALITIES}
    alignment = data_root / "alignment.jsonl"
    missing = [str(path) for path in [*records.values(), alignment] if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing fusion dataset files:\n" + "\n".join(missing))

    if args.resume:
        resume = args.resume.resolve()
        if not resume.is_file():
            raise FileNotFoundError(resume)
        run_dir = args.output_dir.resolve() if args.output_dir else resume.parent
        if run_dir != resume.parent:
            raise ValueError("--resume must be located inside --output-dir.")
    elif args.output_dir:
        run_dir = args.output_dir.resolve()
    else:
        run_dir = Path(r"E:\GenomeAIData\09_pretrained_fusion_runs") / datetime.now().strftime("%Y%m%d_%H%M%S")
    if run_dir.exists() and any(run_dir.iterdir()) and not args.resume:
        raise FileExistsError(f"Output directory is not empty: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    encoders, tokenizers, dims, lengths, manifest = load_pretrained_components(args, device)
    freeze = not args.unfreeze_encoders
    config = MultimodalPretrainingConfig(
        alignment_jsonl=str(alignment), record_paths={k: str(v) for k, v in records.items()},
        max_lengths=lengths, input_dims=dims, output_dir=str(run_dir),
        train_batch_size=args.batch_size, validation_batch_size=args.validation_batch_size,
        grad_accumulation_steps=args.grad_accumulation_steps, num_workers=0,
        pin_memory=device.type == "cuda", singleton_policy="error",
        projection_dim=args.projection_dim, fusion_dim=args.fusion_dim,
        fusion_num_layers=args.fusion_layers, fusion_num_heads=args.fusion_heads,
        fusion_dropout=0.1, learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps, scheduler=args.scheduler, precision=args.precision,
        device=args.device, seed=args.seed, epochs=args.epochs, max_steps=args.max_steps,
        save_every_steps=args.save_every_steps, freeze_encoders=freeze,
        log_every_batches=args.log_every_batches,
    )
    resolved = {**config.__dict__}
    config_path = run_dir / "run_config.json"
    if args.resume:
        if not config_path.is_file():
            raise FileNotFoundError(f"Resume run is missing run_config.json: {config_path}")
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        # Logging cadence is operational only: it must remain adjustable when
        # resuming, including runs created before this option existed.
        previous_training = dict(previous)
        requested_training = dict(resolved)
        previous_training.pop("log_every_batches", None)
        requested_training.pop("log_every_batches", None)
        if previous_training != requested_training:
            raise ValueError("Resume run_config.json does not match the requested training configuration.")
        config_path.write_text(json.dumps(resolved, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    else:
        config_path.write_text(json.dumps(resolved, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (run_dir / "pretrained_initialization.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print("Strict pretrained initialization: PASS")
    print("Native dimensions:", dims, "max lengths:", lengths)
    print("Frozen encoders:", freeze, "device:", device, "output:", run_dir)

    run = run_multimodal_pretraining(config, encoders=encoders, tokenizers=tokenizers, resume_from=args.resume)
    report = {
        "status": "training_completed", "global_step": run.trainer.global_step,
        "history": run.history, "device": str(run.trainer.device), "precision": run.trainer.precision,
        "frozen_encoders": freeze, "native_hidden_dimensions": dims, "max_lengths": lengths,
        "pretrained_initialization": manifest, "test_split_loaded": False,
        "source_dataset_modified": False,
        "peak_cuda_memory_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if device.type == "cuda" else None,
    }
    (run_dir / "training_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    run.train_dataset.close()
    run.validation_dataset.close()
    print(json.dumps({k: report[k] for k in ("status", "global_step", "device", "precision", "frozen_encoders", "peak_cuda_memory_gib")}, indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
