from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from genome_training.pretraining import MultimodalPretrainingConfig


def config(**overrides):
    values = {
        "alignment_jsonl": "data/alignment.jsonl",
        "record_paths": {m: f"data/{m}.jsonl" for m in ("dna", "rna", "protein", "text")},
        "max_lengths": {m: 512 for m in ("dna", "rna", "protein", "text")},
        "input_dims": {m: 256 for m in ("dna", "rna", "protein", "text")},
    }
    values.update(overrides)
    return MultimodalPretrainingConfig(**values)


class MultimodalPretrainingConfigTests(unittest.TestCase):
    def test_default_8gb_starting_configuration(self):
        cfg = config()
        self.assertEqual(cfg.train_batch_size, 2)
        self.assertEqual(cfg.validation_batch_size, 8)
        self.assertEqual(cfg.grad_accumulation_steps, 8)
        self.assertEqual(cfg.precision, "auto")
        self.assertEqual(cfg.device, "auto")

    def test_requires_all_four_modalities(self):
        with self.assertRaises(ValueError):
            config(input_dims={"dna": 256})

    def test_rejects_train_or_validation_batch_below_two(self):
        with self.assertRaises(ValueError):
            config(train_batch_size=1)
        with self.assertRaises(ValueError):
            config(validation_batch_size=1)

    def test_rejects_invalid_length_or_dimension(self):
        with self.assertRaises(ValueError):
            config(max_lengths={"dna": 0, "rna": 512, "protein": 512, "text": 512})
        with self.assertRaises(ValueError):
            config(input_dims={"dna": 256, "rna": 256, "protein": 256, "text": -1})

    def test_pairwise_fusion_configuration(self):
        cfg = config(fusion_dim=128, fusion_num_layers=1, fusion_num_heads=4)
        self.assertEqual(cfg.fusion_dim, 128)
        with self.assertRaises(ValueError):
            config(fusion_dim=127, fusion_num_heads=8)
        with self.assertRaises(ValueError):
            config(fusion_dim=128, fusion_dropout=1.0)

    def test_rejects_invalid_execution_settings(self):
        with self.assertRaises(ValueError):
            config(precision="int8")
        with self.assertRaises(ValueError):
            config(singleton_policy="silently_ignore")
        with self.assertRaises(ValueError):
            config(max_steps=0)

    def test_run_config_is_serialized(self):
        cfg = config()
        with tempfile.TemporaryDirectory() as tmp:
            path = cfg.save_json(Path(tmp) / "run_config.json")
            self.assertTrue(path.is_file())
            content = path.read_text(encoding="utf-8")
            self.assertIn('"train_batch_size": 2', content)
            self.assertIn('"dna": 256', content)


if __name__ == "__main__":
    unittest.main()
