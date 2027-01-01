from pathlib import Path
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]


class TextEncoderBaselineConfigTests(unittest.TestCase):
    def test_formal_text_encoder_baseline(self):
        config = yaml.safe_load(
            (ROOT / "configs" / "biotextgpt.yaml").read_text(encoding="utf-8")
        )
        model = config["model"]

        self.assertEqual(model["d_model"], 512)
        self.assertEqual(model["n_layers"], 6)
        self.assertEqual(model["n_heads"], 8)
        self.assertEqual(model["max_seq_len"], 512)
        self.assertEqual(model["dropout"], 0.1)
        self.assertTrue(model["tie_weights"])
        self.assertEqual(model["d_model"] % model["n_heads"], 0)

    def test_training_starts_with_micro_batch_one_and_accumulation_eight(self):
        config = yaml.safe_load(
            (ROOT / "configs" / "biotextgpt.yaml").read_text(encoding="utf-8")
        )
        training = config["training"]

        self.assertEqual(training["batch_size"], 1)
        self.assertEqual(training["gradient_accumulation_steps"], 8)
        self.assertTrue(training["gradient_checkpointing"])

    def test_256_dimension_comparison_profile_is_available(self):
        config = yaml.safe_load(
            (ROOT / "configs" / "biotextgpt_256.yaml").read_text(encoding="utf-8")
        )
        model = config["model"]

        self.assertEqual(model["d_model"], 256)
        self.assertEqual(model["n_layers"], 6)
        self.assertEqual(model["n_heads"], 8)
        self.assertEqual(model["max_seq_len"], 512)
        self.assertEqual(model["d_model"] % model["n_heads"], 0)
        self.assertEqual(config["output"]["checkpoint_dir"], "checkpoints/text_256")


if __name__ == "__main__":
    unittest.main()
