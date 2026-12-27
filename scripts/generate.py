from __future__ import annotations
import argparse
import sys
from pathlib import Path
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from genomegpt.model import BioTextGPT


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/biotextgpt.pt")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--max-new-tokens", type=int, default=100)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg = ckpt["model_config"]
    model = BioTextGPT(**cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    tokenizer = Tokenizer.from_file(args.tokenizer)
    ids = tokenizer.encode(args.prompt).ids
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    output = model.generate(input_ids, max_new_tokens=args.max_new_tokens)
    print(tokenizer.decode(output[0].tolist()))


if __name__ == "__main__":
    main()
