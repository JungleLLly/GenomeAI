from __future__ import annotations

import unittest

import torch
import torch.nn as nn

from genome_models.fusion import FusionConfig, MultimodalFusionModel


class ToyEncoder(nn.Module):
    def __init__(self, vocab_size: int, hidden_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)

    def encode(self, input_ids, attention_mask=None):
        return self.embedding(input_ids)


class TestFusionConfig(unittest.TestCase):
    def test_rejects_missing_modality_dimensions(self):
        with self.assertRaises(ValueError):
            FusionConfig(input_dims={"text": 32})

    def test_rejects_incompatible_attention_heads(self):
        with self.assertRaises(ValueError):
            FusionConfig(
                input_dims={"text": 32, "dna": 24, "rna": 24, "protein": 16},
                fusion_dim=30,
                num_heads=8,
            )


class TestMultimodalFusionModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.encoders = {
            "text": ToyEncoder(100, 32),
            "dna": ToyEncoder(50, 24),
            "rna": ToyEncoder(50, 24),
            "protein": ToyEncoder(40, 16),
        }
        self.config = FusionConfig(
            input_dims={"text": 32, "dna": 24, "rna": 24, "protein": 16},
            fusion_dim=32,
            num_layers=2,
            num_heads=4,
            dim_feedforward=64,
            dropout=0.0,
        )
        self.model = MultimodalFusionModel(self.encoders, self.config)

    def test_multimodal_forward_shapes(self):
        inputs = {
            "text": {"input_ids": torch.randint(0, 100, (2, 5))},
            "dna": {"input_ids": torch.randint(0, 50, (2, 7))},
            "rna": {"input_ids": torch.randint(0, 50, (2, 6))},
            "protein": {"input_ids": torch.randint(0, 40, (2, 4))},
        }
        output = self.model(inputs)
        self.assertEqual(output["last_hidden_state"].shape, (2, 22, 32))
        self.assertEqual(output["pooled_output"].shape, (2, 32))
        self.assertEqual(set(output["modality_outputs"]), set(inputs))
        self.assertTrue(torch.isfinite(output["last_hidden_state"]).all())

    def test_missing_modality_key(self):
        output = self.model({
            "dna": {"input_ids": torch.randint(0, 50, (2, 7))}
        })
        self.assertEqual(output["last_hidden_state"].shape, (2, 7, 32))

    def test_missing_modality_per_sample(self):
        ids = torch.randint(0, 50, (2, 6))
        mask = torch.tensor([[1, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]])
        text_ids = torch.randint(0, 100, (2, 3))
        text_mask = torch.tensor([[0, 0, 0], [1, 1, 1]])
        output = self.model({
            "text": {"input_ids": text_ids, "attention_mask": text_mask},
            "dna": {"input_ids": ids, "attention_mask": mask},
        })
        # Concatenation order is text then DNA.
        self.assertFalse(output["attention_mask"][0, :3].any())
        self.assertTrue(output["attention_mask"][0, 3:].all())
        self.assertTrue(output["attention_mask"][1, :3].all())
        self.assertFalse(output["attention_mask"][1, 3:].any())
        self.assertTrue(torch.isfinite(output["pooled_output"]).all())

    def test_rejects_sample_without_any_modality(self):
        with self.assertRaises(ValueError):
            self.model({
                "dna": {
                    "input_ids": torch.randint(0, 50, (2, 6)),
                    "attention_mask": torch.zeros(2, 6),
                }
            })

    def test_rejects_batch_size_mismatch(self):
        with self.assertRaises(ValueError):
            self.model({
                "text": {"input_ids": torch.randint(0, 100, (2, 5))},
                "dna": {"input_ids": torch.randint(0, 50, (3, 5))},
            })

    def test_rejects_hidden_dimension_mismatch(self):
        model = MultimodalFusionModel(
            {"dna": ToyEncoder(50, 12)},
            self.config,
        )
        with self.assertRaises(ValueError):
            model({"dna": {"input_ids": torch.randint(0, 50, (2, 5))}})

    def test_backward_reaches_encoders_and_fusion(self):
        output = self.model({
            "text": {"input_ids": torch.randint(0, 100, (2, 5))},
            "dna": {"input_ids": torch.randint(0, 50, (2, 7))},
        })
        loss = output["pooled_output"].square().mean()
        loss.backward()
        self.assertIsNotNone(self.encoders["text"].embedding.weight.grad)
        self.assertIsNotNone(self.encoders["dna"].embedding.weight.grad)
        self.assertIsNotNone(self.model.projections["text"][0].weight.grad)
        self.assertIsNotNone(self.model.fusion_encoder.layers[0].self_attn.in_proj_weight.grad)

    def test_freeze_encoders(self):
        model = MultimodalFusionModel(
            {"dna": ToyEncoder(50, 24)},
            self.config,
            freeze_encoders=True,
        )
        self.assertTrue(all(not p.requires_grad for p in model.encoders["dna"].parameters()))
        self.assertTrue(any(p.requires_grad for p in model.projections.parameters()))

    def test_rejects_unconfigured_modality(self):
        with self.assertRaises(ValueError):
            self.model({"methylation": {"input_ids": torch.ones(1, 2, dtype=torch.long)}})


if __name__ == "__main__":
    unittest.main()
