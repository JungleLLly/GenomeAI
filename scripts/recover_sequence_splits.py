from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts import prepare_protein, prepare_rna

SPLITS = ("validation", "test")


def _file_digest(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rna_rows(input_path: Path, chunk_size: int, stride: int,
              min_valid_fraction: float, seed: int):
    for header, raw_sequence in prepare_rna.parse_fasta(input_path):
        metadata = prepare_rna.parse_header(header)
        sequence, stats = prepare_rna.normalize_rna_sequence(raw_sequence)
        if stats["valid_fraction"] < min_valid_fraction:
            continue
        split = prepare_rna.stable_split(metadata["transcript_id"], seed)
        if split not in SPLITS:
            continue
        for start in range(0, len(sequence), stride):
            end = min(start + chunk_size, len(sequence))
            chunk = sequence[start:end]
            if not chunk:
                continue
            yield split, {
                "transcript_id": metadata["transcript_id"],
                "gene_id": metadata["gene_id"],
                "gene_name": metadata["gene_name"],
                "header": header, "start": start, "end": end,
                "length": len(chunk), "split": split, "sequence": chunk,
                "valid_fraction": stats["valid_fraction"],
                "gc_fraction": stats["gc_fraction"],
                "n_fraction": stats["n_fraction"],
                "sha256": hashlib.sha256(chunk.encode("ascii")).hexdigest(),
            }


def _protein_rows(input_path: Path, chunk_size: int, stride: int,
                  min_length: int, seed: int):
    for header, raw_sequence in prepare_protein.parse_fasta(input_path):
        metadata = prepare_protein.parse_header(header)
        sequence, invalid_symbols = prepare_protein.normalize_protein_sequence(raw_sequence)
        if len(sequence) < min_length:
            continue
        split = prepare_protein.stable_split(metadata["protein_id"], seed)
        if split not in SPLITS:
            continue
        for start in range(0, len(sequence), stride):
            end = min(start + chunk_size, len(sequence))
            chunk = sequence[start:end]
            if not chunk:
                continue
            yield split, {
                **metadata, "header": header, "start": start, "end": end,
                "length": len(chunk), "split": split, "sequence": chunk,
                "invalid_symbols_mapped_to_X": invalid_symbols,
                "sha256": hashlib.sha256(chunk.encode("ascii")).hexdigest(),
            }


def recover(*, modality: str, input_path: Path, output_dir: Path,
            chunk_size: int, stride: int, seed: int,
            min_valid_fraction: float = 0.95, min_length: int = 1,
            expected_md5: str | None = None, dry_run: bool = False,
            overwrite: bool = False) -> dict:
    if modality not in {"rna", "protein"}:
        raise ValueError("modality must be 'rna' or 'protein'")
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if chunk_size <= 0 or stride <= 0:
        raise ValueError("chunk_size and stride must be positive")
    if modality == "rna" and not 0.0 <= min_valid_fraction <= 1.0:
        raise ValueError("min_valid_fraction must be in [0, 1]")
    if modality == "protein" and min_length <= 0:
        raise ValueError("min_length must be positive")

    source_md5 = _file_digest(input_path, "md5")
    if expected_md5 and source_md5.lower() != expected_md5.lower():
        raise ValueError(f"Source MD5 mismatch: expected {expected_md5}, got {source_md5}")

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {split: output_dir / f"{split}.jsonl" for split in SPLITS}
    audit_path = output_dir / "recovery_audit.json"
    existing = [p for p in (*outputs.values(), audit_path) if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite recovery outputs: "
            + ", ".join(str(p) for p in existing)
            + ". Use --overwrite only after reviewing them."
        )

    iterator = (
        _rna_rows(input_path, chunk_size, stride, min_valid_fraction, seed)
        if modality == "rna"
        else _protein_rows(input_path, chunk_size, stride, min_length, seed)
    )
    counts = Counter()
    entity_ids = {split: set() for split in SPLITS}
    temp_paths = {}
    handles = {}
    try:
        if not dry_run:
            for split in SPLITS:
                fd, name = tempfile.mkstemp(
                    prefix=f".{split}.recovery.", suffix=".tmp", dir=str(output_dir)
                )
                temp_paths[split] = Path(name)
                handles[split] = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
        entity_key = "transcript_id" if modality == "rna" else "protein_id"
        for split, row in iterator:
            counts[split] += 1
            entity_ids[split].add(row[entity_key])
            if not dry_run:
                handles[split].write(json.dumps(row, ensure_ascii=True) + "\n")
    except Exception:
        for handle in handles.values():
            handle.close()
        for path in temp_paths.values():
            path.unlink(missing_ok=True)
        raise
    else:
        for handle in handles.values():
            handle.close()

    entity_counts = {split: len(entity_ids[split]) for split in SPLITS}
    window_counts = {split: counts[split] for split in SPLITS}
    if dry_run:
        return {
            "modality": modality, "dry_run": True,
            "source": str(input_path), "source_md5": source_md5,
            "entity_counts": entity_counts, "window_counts": window_counts,
            "outputs_written": False,
        }

    try:
        for split in SPLITS:
            os.replace(temp_paths[split], outputs[split])
        audit = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "modality": modality,
            "source": str(input_path),
            "source_size_bytes": input_path.stat().st_size,
            "source_md5": source_md5,
            "parameters": {
                "chunk_size": chunk_size, "stride": stride, "seed": seed,
                "min_valid_fraction": min_valid_fraction if modality == "rna" else None,
                "min_length": min_length if modality == "protein" else None,
                "split_policy": "sha256(seed:entity_id), 80/10/10",
            },
            "preserved_train": True,
            "entity_counts": entity_counts,
            "window_counts": window_counts,
            "outputs": {
                split: {
                    "path": str(outputs[split]),
                    "size_bytes": outputs[split].stat().st_size,
                    "sha256": _file_digest(outputs[split], "sha256"),
                } for split in SPLITS
            },
        }
        audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    except Exception:
        for path in temp_paths.values():
            path.unlink(missing_ok=True)
        raise

    return {
        "modality": modality, "dry_run": False,
        "source_md5": source_md5, "entity_counts": entity_counts,
        "window_counts": window_counts,
        "outputs": audit["outputs"], "audit": str(audit_path),
        "outputs_written": True,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recover only RNA/Protein validation and test JSONL splits from FASTA."
    )
    parser.add_argument("--modality", choices=("rna", "protein"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-valid-fraction", type=float, default=0.95)
    parser.add_argument("--min-length", type=int, default=1)
    parser.add_argument("--expected-md5")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    defaults = {
        "rna": (4096, 2048, PROJECT_ROOT / "data/processed/rna/full"),
        "protein": (1024, 1024, PROJECT_ROOT / "data/processed/protein/full"),
    }
    default_chunk, default_stride, default_dir = defaults[args.modality]
    result = recover(
        modality=args.modality, input_path=args.input,
        output_dir=args.output_dir or default_dir,
        chunk_size=args.chunk_size or default_chunk,
        stride=args.stride or default_stride, seed=args.seed,
        min_valid_fraction=args.min_valid_fraction, min_length=args.min_length,
        expected_md5=args.expected_md5, dry_run=args.dry_run,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
