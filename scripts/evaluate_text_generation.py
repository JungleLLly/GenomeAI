"""Generate fixed biomedical samples from a trained BioTextGPT checkpoint.

This is a qualitative generation smoke evaluation, not a factuality benchmark.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from check_text_checkpoint import load_text_checkpoint


DEFAULT_PROMPTS = (
    "DNA replication is the biological process in which",
    "A gene is a segment of DNA that",
    "Messenger RNA (mRNA) carries genetic information from",
    "Protein folding describes the process by which",
    "The human genome contains regulatory sequences that",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_special_token_ids(tokenizer: Tokenizer) -> set[int]:
    """Identify conventional angle-bracket special tokens from the tokenizer vocabulary."""
    return {
        int(token_id)
        for token, token_id in tokenizer.get_vocab().items()
        if len(token) >= 3 and token.startswith("<") and token.endswith(">")
    }


def prepare_prompt_ids(
    tokenizer: Tokenizer,
    prompt: str,
    *,
    max_seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    if not prompt.strip():
        raise ValueError("Prompt must not be empty.")
    if max_seq_len < 1:
        raise ValueError("max_seq_len must be positive.")
    ids = tokenizer.encode(prompt).ids
    if not ids:
        raise ValueError("Prompt tokenized to an empty sequence.")
    ids = ids[-max_seq_len:]
    return torch.tensor([ids], dtype=torch.long, device=device)


def analyze_generated_tokens(
    token_ids: list[int],
    special_token_ids: set[int] | None = None,
) -> dict:
    """Return transparent, lightweight repetition and special-token diagnostics."""
    special_token_ids = special_token_ids or set()
    count = len(token_ids)
    unique_count = len(set(token_ids))
    bigrams = list(zip(token_ids, token_ids[1:]))
    unique_bigrams = len(set(bigrams))
    special_count = sum(token_id in special_token_ids for token_id in token_ids)
    return {
        "generated_tokens": count,
        "unique_tokens": unique_count,
        "unique_token_ratio": unique_count / count if count else 0.0,
        "repeated_token_ratio": 1.0 - unique_count / count if count else 0.0,
        "bigram_count": len(bigrams),
        "repeated_bigram_ratio": (
            1.0 - unique_bigrams / len(bigrams) if bigrams else 0.0
        ),
        "special_token_count": special_count,
        "special_token_ratio": special_count / count if count else 0.0,
        "empty_generation": count == 0,
    }


def generate_sample(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    max_seq_len: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    seed: int,
    device: torch.device,
    use_bf16: bool,
    special_token_ids: set[int] | None = None,
) -> dict:
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive.")
    if temperature <= 0:
        raise ValueError("temperature must be positive.")
    if top_k < 1:
        raise ValueError("top_k must be positive.")

    set_seed(seed)
    input_ids = prepare_prompt_ids(
        tokenizer, prompt, max_seq_len=max_seq_len, device=device
    )
    prompt_token_count = input_ids.size(1)
    model.eval()
    with torch.inference_mode():
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=use_bf16,
        ):
            output_ids = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
            )

    if not isinstance(output_ids, torch.Tensor) or output_ids.ndim != 2:
        raise RuntimeError("model.generate() must return a rank-2 token tensor.")
    if output_ids.size(0) != 1 or output_ids.size(1) < prompt_token_count:
        raise RuntimeError("model.generate() returned an invalid output shape.")
    generated_ids = output_ids[0, prompt_token_count:].detach().cpu().tolist()
    diagnostics = analyze_generated_tokens(generated_ids, special_token_ids)
    return {
        "prompt": prompt,
        "prompt_tokens": prompt_token_count,
        "generated_token_ids": generated_ids,
        "generated_text": tokenizer.decode(generated_ids, skip_special_tokens=True),
        "diagnostics": diagnostics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "best.pt")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "biotextgpt.yaml")
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer" / "tokenizer.json")
    parser.add_argument("--output", type=Path, default=ROOT / "reports" / "text_generation_evaluation.json")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--prompts",
        type=Path,
        default=None,
        help="Optional UTF-8 text file with one non-empty prompt per line.",
    )
    args = parser.parse_args()

    if args.max_new_tokens < 1 or args.temperature <= 0 or args.top_k < 1:
        raise SystemExit("Generation settings must be positive.")
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available.")

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    prompts = (
        tuple(line.strip() for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip())
        if args.prompts is not None
        else DEFAULT_PROMPTS
    )
    if not prompts:
        raise SystemExit("No non-empty prompts were supplied.")

    model, state, metadata, _ = load_text_checkpoint(
        args.checkpoint, args.config, args.tokenizer, device
    )
    model_config = metadata["model_config"]
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    special_ids = find_special_token_ids(tokenizer)

    samples = [
        generate_sample(
            model,
            tokenizer,
            prompt,
            max_seq_len=int(model_config["max_seq_len"]),
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            seed=args.seed + index,
            device=device,
            use_bf16=use_bf16,
            special_token_ids=special_ids,
        )
        for index, prompt in enumerate(prompts)
    ]

    result = {
        "schema_version": 1,
        "evaluation": "text_generation_smoke",
        "modality": state.modality,
        "checkpoint": str(args.checkpoint),
        "checkpoint_global_step": state.global_step,
        "checkpoint_best_metric": state.best_metric,
        "model_config": model_config,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "precision": "bfloat16 autocast" if use_bf16 else "float32",
        "generation_config": {
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "base_seed": args.seed,
            "seed_policy": "base_seed_plus_prompt_index",
        },
        "special_token_ids": sorted(special_ids),
        "sample_count": len(samples),
        "samples": samples,
        "limitations": [
            "Repetition and special-token diagnostics are heuristics, not a language-quality score.",
            "Fluent text does not establish biomedical factual accuracy or clinical safety.",
            "Review generated samples manually and use a separate evidence-based benchmark for factuality.",
        ],
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print("Text generation evaluation: PASS")
    print(f"Checkpoint step: {state.global_step}")
    print(f"Samples: {len(samples)}")
    for index, sample in enumerate(samples, start=1):
        print(f"\n[{index}] {sample['prompt']}")
        print(sample["generated_text"])
        print("Diagnostics:", sample["diagnostics"])
    print("Report:", args.output)


if __name__ == "__main__":
    main()
