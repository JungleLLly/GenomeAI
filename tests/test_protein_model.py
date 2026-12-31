import tempfile
import unittest
from pathlib import Path

import torch

from genome_models.protein.config import ProteinConfig
from genome_models.protein.model import ProteinTransformer


class TestProteinConfig(unittest.TestCase):
    def test_defaults_and_json_round_trip(self):
        config = ProteinConfig()
        self.assertEqual(config.vocab_size, 31)
        self.assertEqual(config.d_model, 256)
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "protein_config.json"
            config.save_json(path)
            self.assertEqual(
                ProteinConfig.from_json(path).to_dict(),
                config.to_dict(),
            )

    def test_rejects_vocab_mismatch(self):
        with self.assertRaises(ValueError):
            ProteinConfig(vocab_size=30)


class TestProteinTransformer(unittest.TestCase):
    def setUp(self):
        self.config = ProteinConfig(
            max_length=32,
            d_model=32,
            num_layers=1,
            num_heads=4,
            dim_feedforward=64,
            dropout=0.0,
        )
        self.model = ProteinTransformer(self.config)
        self.input_ids = torch.randint(5, 31, (2, 16))
        self.attention_mask = torch.ones(2, 16, dtype=torch.long)
        self.labels = self.input_ids.clone()
        self.labels[:, :3] = -100

    def test_forward_loss_and_backward(self):
        outputs = self.model(self.input_ids, self.attention_mask, self.labels)
        self.assertEqual(outputs["logits"].shape, (2, 16, 31))
        self.assertTrue(torch.isfinite(outputs["loss"]).item())
        outputs["loss"].backward()
        self.assertIsNotNone(self.model.embeddings.token_embeddings.weight.grad)

    def test_weight_tying(self):
        self.assertIs(
            self.model.embeddings.token_embeddings.weight,
            self.model.mlm_head.decoder.weight,
        )

    def test_rejects_invalid_token_id(self):
        invalid = self.input_ids.clone()
        invalid[0, 0] = self.config.vocab_size
        with self.assertRaises(ValueError):
            self.model(invalid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
