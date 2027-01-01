from __future__ import annotations

import unittest

import torch

from genome_models.fusion import CrossModalFusion, FusionOutput
from genome_models.interfaces import EncoderOutput


def make_output(modality: str, batch: int, length: int, hidden: int) -> EncoderOutput:
    values = torch.randn(batch, length, hidden)
    mask = torch.ones(batch, length, dtype=torch.bool)
    if length > 1:
        mask[:, -1] = False
    pooled = (
        values * mask.unsqueeze(-1)
    ).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)
    return EncoderOutput(
        modality=modality,
        token_embeddings=values,
        attention_mask=mask,
        pooled_embedding=pooled,
    )


class CrossModalFusionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.fusion = CrossModalFusion(
            input_dims={"dna": 12, "rna": 10, "protein": 8, "text": 16},
            fusion_dim=32,
            num_layers=2,
            num_heads=4,
            dropout=0.0,
        )

    def test_fuses_all_four_modalities_to_common_dimension(self):
        outputs = {
            "dna": make_output("dna", 2, 5, 12),
            "rna": make_output("rna", 2, 4, 10),
            "protein": make_output("protein", 2, 3, 8),
            "text": make_output("text", 2, 6, 16),
        }
        result = self.fusion(outputs)
        self.assertIsInstance(result, FusionOutput)
        self.assertEqual(result.modalities, ("dna", "rna", "protein", "text"))
        self.assertEqual(tuple(result.token_embeddings.shape), (2, 18, 32))
        self.assertEqual(tuple(result.attention_mask.shape), (2, 18))
        self.assertEqual(tuple(result.pooled_embedding.shape), (2, 32))
        self.assertEqual(tuple(result.modality_ids.shape), (18,))

    def test_supports_partial_modality_batches(self):
        result = self.fusion({
            "dna": make_output("dna", 2, 4, 12),
            "protein": make_output("protein", 2, 3, 8),
        })
        self.assertEqual(result.modalities, ("dna", "protein"))
        self.assertEqual(tuple(result.token_embeddings.shape), (2, 7, 32))

    def test_padding_mask_is_preserved_across_concatenation(self):
        result = self.fusion({
            "dna": make_output("dna", 1, 4, 12),
            "text": make_output("text", 1, 3, 16),
        })
        self.assertEqual(
            result.attention_mask.tolist(),
            [[True, True, True, False, True, True, False]],
        )

    def test_gradients_flow_to_projection_and_fusion_layers(self):
        result = self.fusion({
            "dna": make_output("dna", 2, 4, 12),
            "text": make_output("text", 2, 3, 16),
        })
        result.pooled_embedding.square().mean().backward()
        self.assertIsNotNone(self.fusion.projections["dna"].weight.grad)
        self.assertIsNotNone(self.fusion.projections["text"].weight.grad)
        self.assertIsNotNone(self.fusion.modality_embeddings["dna"].grad)

    def test_rejects_empty_input(self):
        with self.assertRaisesRegex(ValueError, "At least one"):
            self.fusion({})

    def test_rejects_unconfigured_modality(self):
        with self.assertRaisesRegex(ValueError, "not configured"):
            self.fusion({"rna": make_output("rna", 1, 2, 10)} if "rna" not in self.fusion.input_dims else {"unknown": make_output("dna", 1, 2, 12)})

    def test_rejects_hidden_dimension_mismatch(self):
        with self.assertRaisesRegex(ValueError, "hidden size mismatch"):
            self.fusion({"dna": make_output("dna", 1, 3, 11)})

    def test_rejects_batch_size_mismatch(self):
        with self.assertRaisesRegex(ValueError, "same batch size"):
            self.fusion({
                "dna": make_output("dna", 2, 3, 12),
                "text": make_output("text", 1, 3, 16),
            })

    def test_rejects_all_padding_for_a_modality(self):
        empty = make_output("dna", 1, 3, 12)
        empty = EncoderOutput(
            modality="dna",
            token_embeddings=empty.token_embeddings,
            attention_mask=torch.zeros(1, 3, dtype=torch.bool),
            pooled_embedding=torch.zeros(1, 12),
        )
        with self.assertRaisesRegex(ValueError, "active token"):
            self.fusion({"dna": empty})


if __name__ == "__main__":
    unittest.main()
