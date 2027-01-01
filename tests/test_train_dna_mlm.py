import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from genome_models.dna.config import DNAConfig
from genome_models.dna.model import DNATransformer
from genome_training.checkpoint import CheckpointManager
from scripts import train_dna_mlm


class TestDNATrainingSmoke(unittest.TestCase):
    def _write_dataset(self, path: Path) -> None:
        record = {
            "chromosome": "chr22",
            "start": 0,
            "end": 2048,
            "sequence": "ACGT" * 512,
            "split": "train",
        }
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    def test_one_step_unified_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            train_path = root / "train.jsonl"
            validation_path = root / "validation.jsonl"
            self._write_dataset(train_path)
            self._write_dataset(validation_path)
            output_dir = root / "checkpoints"

            small_config = DNAConfig(
                max_length=64,
                d_model=16,
                num_layers=1,
                num_heads=4,
                dim_feedforward=32,
                dropout=0.0,
            )
            arguments = [
                "train_dna_mlm.py",
                "--max-steps", "1",
                "--batch-size", "1",
                "--warmup-steps", "0",
                "--eval-interval", "1",
                "--save-interval", "1",
                "--device", "cpu",
                "--precision", "fp32",
                "--train-path", str(train_path),
                "--validation-path", str(validation_path),
                "--output-dir", str(output_dir),
            ]
            with (
                patch("sys.argv", arguments),
                patch("scripts.train_dna_mlm.DNAConfig", return_value=small_config),
            ):
                self.assertEqual(train_dna_mlm.main(), 0)

            checkpoint_path = output_dir / "latest.pt"
            checkpoint = torch.load(
                checkpoint_path, map_location="cpu", weights_only=False
            )
            self.assertEqual(checkpoint["format"], "genomeai.training_checkpoint")
            self.assertEqual(checkpoint["modality"], "dna")
            self.assertEqual(checkpoint["global_step"], 1)
            self.assertEqual(checkpoint["training_state"]["global_step"], 1)
            self.assertEqual(checkpoint["extra"]["legacy_format"], "dna_mlm_v1")

            log_path = output_dir / "training_log.jsonl"
            events = [json.loads(line) for line in log_path.read_text(
                encoding="utf-8"
            ).splitlines()]
            self.assertTrue(events)
            self.assertTrue(all(event["modality"] == "dna" for event in events))
            self.assertTrue(all("event" in event and "metrics" in event for event in events))

            with (
                patch("sys.argv", arguments + ["--resume"]),
                patch("scripts.train_dna_mlm.DNAConfig", return_value=small_config),
            ):
                self.assertEqual(train_dna_mlm.main(), 0)
            resumed_events = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(resumed_events), len(events))

    def test_legacy_dna_checkpoint_is_loadable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = DNAConfig(
                max_length=64,
                d_model=16,
                num_layers=1,
                num_heads=4,
                dim_feedforward=32,
                dropout=0.0,
            )
            model = DNATransformer(config)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lr_lambda=lambda step: 1.0
            )
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            legacy_path = root / "legacy.pt"
            torch.save(
                {
                    "step": 5,
                    "best_val_loss": 2.5,
                    "model_config": config.to_dict(),
                    "train_config": {},
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": None,
                    "torch_rng_state": torch.get_rng_state(),
                    "python_rng_state": random.getstate(),
                    "cuda_rng_state": None,
                },
                legacy_path,
            )
            restored_model = DNATransformer(config)
            restored_optimizer = torch.optim.AdamW(
                restored_model.parameters(), lr=1e-3
            )
            restored_scheduler = torch.optim.lr_scheduler.LambdaLR(
                restored_optimizer, lr_lambda=lambda step: 1.0
            )
            restored_scaler = torch.amp.GradScaler("cuda", enabled=False)
            manager = CheckpointManager(root / "unified", modality="dna")
            state, best_loss = train_dna_mlm.load_checkpoint(
                legacy_path,
                manager,
                restored_model,
                restored_optimizer,
                restored_scheduler,
                restored_scaler,
                torch.device("cpu"),
                config,
            )
            self.assertEqual(state.global_step, 5)
            self.assertEqual(best_loss, 2.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
