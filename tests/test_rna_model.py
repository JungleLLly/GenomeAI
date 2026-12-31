import tempfile
import unittest

import torch

from genome_models.rna.config import RNAConfig
from genome_models.rna.model import RNATransformer


class TestRNATransformer(unittest.TestCase):
    def test_rna_forward_and_save_load(self):
        config = RNAConfig(
            vocab_size=4101,
            max_length=64,
            d_model=64,
            num_layers=2,
            num_heads=4,
            dim_feedforward=128,
            dropout=0.0,
        )
        model = RNATransformer(config)
        input_ids = torch.randint(5, config.vocab_size, (2, 32))
        attention_mask = torch.ones(2, 32, dtype=torch.long)
        labels = input_ids.clone()

        output = model(input_ids, attention_mask, labels)
        self.assertEqual(
            output["logits"].shape,
            (2, 32, config.vocab_size),
        )
        self.assertTrue(torch.isfinite(output["loss"]).item())

        with tempfile.TemporaryDirectory() as temp_dir:
            path = temp_dir + "/rna.pt"
            torch.save(
                {
                    "config": config.to_dict(),
                    "model_state_dict": model.state_dict(),
                },
                path,
            )
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            restored_config = RNAConfig.from_dict(checkpoint["config"])
            restored = RNATransformer(restored_config)
            restored.load_state_dict(checkpoint["model_state_dict"])
            with torch.no_grad():
                original_logits = model(input_ids, attention_mask)["logits"]
                restored_logits = restored(input_ids, attention_mask)["logits"]
            self.assertTrue(torch.allclose(original_logits, restored_logits))


if __name__ == "__main__":
    unittest.main(verbosity=2)
