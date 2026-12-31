import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from genome_models.protein.config import ProteinConfig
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
                weights_only=True,
            )
            self.assertEqual(checkpoint["model_type"], "protein_amino_acid_mlm")
            self.assertEqual(checkpoint["completed_step"], 1)
            self.assertTrue((output_dir / "training_log.jsonl").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
