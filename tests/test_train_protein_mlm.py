import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from genome_models.protein.config import ProteinConfig
from genome_models.protein.model import ProteinTransformer
from genome_training.checkpoint import CheckpointManager
from genome_training.state import TrainingState
from scripts import train_protein_mlm


class TestProteinTrainingSmoke(unittest.TestCase):
    def test_one_step_training_and_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            train_path = root / "train.jsonl"
            validation_path = root / "validation.jsonl"
            row = {
                "protein_id": "NP_SMOKE.1",
                "sequence": "ACDEFGHIKLMNPQRSTVWY",
            }
            line = json.dumps(row) + "\n"
            train_path.write_text(line, encoding="utf-8")
            validation_path.write_text(line, encoding="utf-8")
            output_dir = root / "checkpoints"
            test_config = ProteinConfig(
                max_length=16,
                d_model=16,
                num_layers=1,
                num_heads=4,
                dim_feedforward=32,
                dropout=0.0,
            )
            arguments = [
                "train_protein_mlm.py",
                "--max-steps",
                "1",
                "--batch-size",
                "1",
                "--warmup-steps",
                "0",
                "--eval-interval",
                "1",
                "--save-interval",
                "1",
                "--device",
                "cpu",
                "--precision",
                "fp32",
                "--train-path",
                str(train_path),
                "--validation-path",
                str(validation_path),
                "--output-dir",
                str(output_dir),
            ]
            with (
                patch("sys.argv", arguments),
                patch(
                    "scripts.train_protein_mlm.ProteinConfig",
                    return_value=test_config,
                ),
            ):
                self.assertEqual(train_protein_mlm.main(), 0)

            checkpoint_path = output_dir / "latest.pt"
            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=False,
            )
            self.assertEqual(checkpoint["format"], "genomeai.training_checkpoint")
            self.assertEqual(checkpoint["modality"], "protein")
            self.assertEqual(checkpoint["global_step"], 1)
            self.assertEqual(checkpoint["training_state"]["global_step"], 1)
            self.assertEqual(
                checkpoint["extra"]["legacy_model_type"],
                "protein_amino_acid_mlm",
            )
            self.assertTrue((output_dir / "training_log.jsonl").exists())
            events = [
                json.loads(line)
                for line in (output_dir / "training_log.jsonl").read_text(
                    encoding="utf-8"
                ).splitlines()
            ]
            self.assertTrue(events)
            self.assertTrue(all(event["modality"] == "protein" for event in events))
            self.assertTrue(all("event" in event and "metrics" in event for event in events))

            # Resuming from the newly written unified checkpoint at the same
            # max step must load successfully without truncating the event log.
            with (
                patch("sys.argv", arguments + ["--resume"]),
                patch(
                    "scripts.train_protein_mlm.ProteinConfig",
                    return_value=test_config,
                ),
            ):
                self.assertEqual(train_protein_mlm.main(), 0)
            resumed_events = (output_dir / "training_log.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            self.assertEqual(len(resumed_events), len(events))


    def test_legacy_checkpoint_is_still_loadable(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = ProteinConfig(
                max_length=16,
                d_model=16,
                num_layers=1,
                num_heads=4,
                dim_feedforward=32,
                dropout=0.0,
            )
            model = ProteinTransformer(config)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lr_lambda=lambda step: 1.0
            )
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            legacy_path = root / "legacy.pt"
            torch.save(
                {
                    "model_type": "protein_amino_acid_mlm",
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                    "completed_step": 7,
                    "best_validation_loss": 1.25,
                    "python_rng_state": random.getstate(),
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": None,
                },
                legacy_path,
            )

            restored_model = ProteinTransformer(config)
            restored_optimizer = torch.optim.AdamW(
                restored_model.parameters(), lr=1e-3
            )
            restored_scheduler = torch.optim.lr_scheduler.LambdaLR(
                restored_optimizer, lr_lambda=lambda step: 1.0
            )
            restored_scaler = torch.amp.GradScaler("cuda", enabled=False)
            manager = CheckpointManager(root / "new", modality="protein")
            state, best_loss = train_protein_mlm.load_checkpoint(
                legacy_path,
                manager,
                restored_model,
                restored_optimizer,
                restored_scheduler,
                restored_scaler,
                torch.device("cpu"),
                config,
            )
            self.assertEqual(state.global_step, 7)
            self.assertEqual(best_loss, 1.25)


if __name__ == "__main__":
    unittest.main(verbosity=2)
