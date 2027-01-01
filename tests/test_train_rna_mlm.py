import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from genome_models.rna.config import RNAConfig
from genome_models.rna.model import RNATransformer
from genome_training.checkpoint import CheckpointManager
from scripts import train_rna_mlm


class TestRNATrainingSmoke(unittest.TestCase):
    def _arguments(self, root: Path):
        train_path = root / "train.jsonl"
        validation_path = root / "validation.jsonl"
        row = {"transcript_id": "NM_SMOKE.1", "gene_id": "1", "sequence": "ACGU" * 96}
        line = json.dumps(row) + "\n"
        train_path.write_text(line, encoding="utf-8")
        validation_path.write_text(line, encoding="utf-8")
        output = root / "checkpoints"
        args = [
            "train_rna_mlm.py", "--max-steps", "1", "--batch-size", "1",
            "--warmup-steps", "0", "--eval-interval", "1", "--save-interval", "1",
            "--device", "cpu", "--precision", "fp32",
            "--train-path", str(train_path), "--validation-path", str(validation_path),
            "--output-dir", str(output),
        ]
        config = RNAConfig(max_length=32, d_model=16, num_layers=1,
                           num_heads=4, dim_feedforward=32, dropout=0.0)
        return args, config, output

    def test_one_step_unified_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            args, config, output = self._arguments(Path(temp_dir))
            with patch("sys.argv", args), patch("scripts.train_rna_mlm.RNAConfig", return_value=config):
                self.assertEqual(train_rna_mlm.main(), 0)
            checkpoint = torch.load(output / "latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(checkpoint["format"], "genomeai.training_checkpoint")
            self.assertEqual(checkpoint["modality"], "rna")
            self.assertEqual(checkpoint["training_state"]["global_step"], 1)
            self.assertEqual(checkpoint["extra"]["legacy_model_type"], "rna_transcript_mlm")
            log_path = output / "training_log.jsonl"
            events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertTrue(events)
            self.assertTrue(all(item["modality"] == "rna" for item in events))
            self.assertTrue(any(item["event"] == "validation" for item in events))
            with patch("sys.argv", args + ["--resume"]), patch(
                "scripts.train_rna_mlm.RNAConfig", return_value=config
            ):
                self.assertEqual(train_rna_mlm.main(), 0)
            self.assertEqual(len(log_path.read_text(encoding="utf-8").splitlines()), len(events))

    def test_legacy_rna_checkpoint_is_loadable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = RNAConfig(max_length=32, d_model=16, num_layers=1,
                               num_heads=4, dim_feedforward=32, dropout=0.0)
            model = RNATransformer(config)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0)
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            legacy = root / "legacy.pt"
            torch.save({
                "model_type": "rna_transcript_mlm",
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "completed_step": 9,
                "best_validation_loss": 1.5,
                "python_rng_state": random.getstate(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": None,
            }, legacy)
            restored = RNATransformer(config)
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-3)
            restored_scheduler = torch.optim.lr_scheduler.LambdaLR(
                restored_optimizer, lr_lambda=lambda step: 1.0
            )
            restored_scaler = torch.amp.GradScaler("cuda", enabled=False)
            manager = CheckpointManager(root / "new", modality="rna")
            state, best = train_rna_mlm.load_checkpoint(
                legacy, manager, restored, restored_optimizer, restored_scheduler,
                restored_scaler, torch.device("cpu"), config,
            )
            self.assertEqual(state.global_step, 9)
            self.assertEqual(best, 1.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
