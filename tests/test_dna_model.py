from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from genome_models.dna.config import DNAConfig
from genome_models.dna.model import DNATransformer


class TestDNAConfig(unittest.TestCase):

    def test_default_config(self):

        config = DNAConfig()

        self.assertEqual(config.vocab_size, 4101)
        self.assertEqual(config.d_model, 256)
        self.assertEqual(config.num_layers, 6)
        self.assertEqual(config.num_heads, 8)

    def test_invalid_head_dimension(self):

        with self.assertRaises(ValueError):

            DNAConfig(
                d_model=250,
                num_heads=8,
            )

    def test_config_json(self):

        config = DNAConfig()

        with tempfile.TemporaryDirectory() as temp_dir:

            path = Path(temp_dir) / "config.json"

            config.save_json(path)

            loaded = DNAConfig.from_json(path)

            self.assertEqual(
                config.to_dict(),
                loaded.to_dict(),
            )


class TestDNATransformer(unittest.TestCase):

    def setUp(self):

        torch.manual_seed(42)

        self.config = DNAConfig(
            vocab_size=4101,
            max_length=64,
            d_model=64,
            num_layers=2,
            num_heads=4,
            dim_feedforward=128,
            dropout=0.0,
        )

        self.model = DNATransformer(self.config)

        self.batch_size = 2
        self.sequence_length = 32

        self.input_ids = torch.randint(
            low=5,
            high=self.config.vocab_size,
            size=(
                self.batch_size,
                self.sequence_length,
            ),
        )

        self.attention_mask = torch.ones(
            self.batch_size,
            self.sequence_length,
            dtype=torch.long,
        )

        self.labels = self.input_ids.clone()

        self.labels[:, :5] = -100

    def test_model_initialization(self):

        self.assertIsInstance(
            self.model,
            DNATransformer,
        )

    def test_forward_output_shapes(self):

        outputs = self.model(
            input_ids=self.input_ids,
            attention_mask=self.attention_mask,
        )

        self.assertEqual(
            outputs["logits"].shape,
            (
                self.batch_size,
                self.sequence_length,
                self.config.vocab_size,
            ),
        )

        self.assertIsNone(outputs["loss"])

    def test_forward_with_loss(self):

        outputs = self.model(
            input_ids=self.input_ids,
            attention_mask=self.attention_mask,
            labels=self.labels,
        )

        self.assertIsNotNone(outputs["loss"])

        self.assertEqual(
            outputs["loss"].ndim,
            0,
        )

        self.assertTrue(
            torch.isfinite(outputs["loss"]).item()
        )

    def test_ignore_index(self):

        labels = torch.full_like(
            self.input_ids,
            -100,
        )

        outputs = self.model(
            input_ids=self.input_ids,
            attention_mask=self.attention_mask,
            labels=labels,
        )

        self.assertTrue(
            torch.isnan(outputs["loss"]).item()
        )

    def test_backward(self):

        outputs = self.model(
            input_ids=self.input_ids,
            attention_mask=self.attention_mask,
            labels=self.labels,
        )

        outputs["loss"].backward()

        self.assertIsNotNone(
            self.model.embeddings.token_embeddings.weight.grad
        )

    def test_padding_mask(self):

        attention_mask = torch.ones(
            self.batch_size,
            self.sequence_length,
            dtype=torch.long,
        )

        attention_mask[:, -4:] = 0

        input_ids = self.input_ids.clone()
        input_ids[:, -4:] = 0

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        self.assertEqual(
            outputs["logits"].shape[1],
            self.sequence_length,
        )

        self.assertTrue(
            torch.isfinite(outputs["logits"]).all().item()
        )

    def test_weight_tying(self):

        input_weight = (
            self.model.embeddings.token_embeddings.weight
        )

        output_weight = self.model.mlm_head.decoder.weight

        self.assertIs(
            input_weight,
            output_weight,
        )

    def test_parameter_summary(self):

        summary = self.model.parameter_summary()

        self.assertGreater(
            summary["total_parameters"],
            0,
        )

        self.assertEqual(
            summary["total_parameters"],
            summary["trainable_parameters"],
            "Default model should have all parameters trainable.",
        )

    def test_input_length_too_long(self):

        input_ids = torch.randint(
            5,
            self.config.vocab_size,
            (1, self.config.max_length + 1),
        )

        with self.assertRaises(ValueError):

            self.model(input_ids)

    def test_invalid_token_id(self):

        input_ids = self.input_ids.clone()

        input_ids[0, 0] = self.config.vocab_size

        with self.assertRaises(ValueError):

            self.model(input_ids)

    def test_attention_mask_shape(self):

        bad_mask = torch.ones(
            self.batch_size,
            self.sequence_length - 1,
        )

        with self.assertRaises(ValueError):

            self.model(
                input_ids=self.input_ids,
                attention_mask=bad_mask,
            )

    def test_label_shape(self):

        bad_labels = torch.zeros(
            self.batch_size,
            self.sequence_length - 1,
            dtype=torch.long,
        )

        with self.assertRaises(ValueError):

            self.model(
                input_ids=self.input_ids,
                labels=bad_labels,
            )

    def test_save_and_load(self):

        self.model.eval()

        with torch.no_grad():

            original = self.model(
                self.input_ids,
                self.attention_mask,
            )["logits"]

        with tempfile.TemporaryDirectory() as temp_dir:

            path = Path(temp_dir) / "model.pt"

            torch.save(
                {
                    "config": self.config.to_dict(),
                    "model_state_dict": self.model.state_dict(),
                },
                path,
            )

            checkpoint = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            )

            new_config = DNAConfig.from_dict(
                checkpoint["config"]
            )

            new_model = DNATransformer(new_config)

            new_model.load_state_dict(
                checkpoint["model_state_dict"]
            )

            new_model.eval()

            with torch.no_grad():

                restored = new_model(
                    self.input_ids,
                    self.attention_mask,
                )["logits"]

            self.assertTrue(
                torch.allclose(
                    original,
                    restored,
                    atol=1e-6,
                )
            )


if __name__ == "__main__":
    unittest.main()