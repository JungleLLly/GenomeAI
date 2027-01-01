from __future__ import annotations

import unittest

import torch

from genome_models.alignment import EncodedAlignmentBatch, EncodedAlignmentPair
from genome_models.contrastive import MultimodalContrastiveLoss
from genome_models.interfaces import EncoderOutput


def _output(modality: str, values: torch.Tensor) -> EncoderOutput:
    batch = values.shape[0]
    return EncoderOutput(
        modality=modality,
        token_embeddings=values.unsqueeze(1),
        attention_mask=torch.ones((batch, 1), dtype=torch.bool),
        pooled_embedding=values,
    )


def _batch() -> EncodedAlignmentBatch:
    source = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    target = source.clone()
    pair = EncodedAlignmentPair(
        source=_output("dna", source),
        target=_output("protein", target),
        metadata=tuple({"example_id": str(i)} for i in range(3)),
    )
    return EncodedAlignmentBatch({"dna_to_protein": pair})


class MultimodalContrastiveLossTests(unittest.TestCase):
    def test_identical_aligned_vectors_have_low_loss(self):
        objective = MultimodalContrastiveLoss(
            {"dna": 3, "protein": 3}, projection_dim=3, temperature=0.05
        )
        with torch.no_grad():
            for projection in objective.projections.values():
                projection.weight.copy_(torch.eye(3))
                projection.bias.zero_()
        result = objective(_batch())
        self.assertLess(float(result.loss), 0.01)
        self.assertEqual(result.group_batch_sizes, {"dna_to_protein": 3})

    def test_loss_is_finite_and_backpropagates(self):
        objective = MultimodalContrastiveLoss({"dna": 3, "protein": 3})
        result = objective(_batch())
        self.assertTrue(torch.isfinite(result.loss))
        result.loss.backward()
        self.assertIsNotNone(objective.projections["dna"].weight.grad)
        self.assertIsNotNone(objective.projections["protein"].weight.grad)
        self.assertIsNotNone(objective.log_temperature.grad)

    def test_supports_different_native_dimensions_and_multiple_groups(self):
        pair = EncodedAlignmentPair(
            source=_output("rna", torch.randn(2, 4)),
            target=_output("text", torch.randn(2, 6)),
            metadata=({"example_id": "a"}, {"example_id": "b"}),
        )
        batch = EncodedAlignmentBatch({
            "rna_to_text": pair,
            "dna_to_protein": _batch().groups["dna_to_protein"],
        })
        objective = MultimodalContrastiveLoss(
            {"dna": 3, "protein": 3, "rna": 4, "text": 6}, projection_dim=8
        )
        result = objective(batch)
        self.assertEqual(set(result.group_losses), {"dna_to_protein", "rna_to_text"})
        self.assertTrue(torch.isfinite(result.loss))

    def test_single_pair_is_finite_but_has_no_in_batch_negatives(self):
        pair = EncodedAlignmentPair(
            source=_output("dna", torch.tensor([[1.0, 0.0, 0.0]])),
            target=_output("protein", torch.tensor([[1.0, 0.0, 0.0]])),
            metadata=({"example_id": "only"},),
        )
        objective = MultimodalContrastiveLoss({"dna": 3, "protein": 3})
        result = objective(EncodedAlignmentBatch({"dna_to_protein": pair}))
        self.assertTrue(torch.isfinite(result.loss))
        self.assertEqual(float(result.loss), 0.0)

    def test_rejects_hidden_dimension_mismatch(self):
        objective = MultimodalContrastiveLoss({"dna": 2, "protein": 3})
        with self.assertRaisesRegex(ValueError, "hidden size mismatch"):
            objective(_batch())

    def test_rejects_non_finite_embeddings(self):
        pair = EncodedAlignmentPair(
            source=_output("dna", torch.tensor([[float("nan"), 0.0, 0.0]])),
            target=_output("protein", torch.tensor([[1.0, 0.0, 0.0]])),
            metadata=({"example_id": "x"},),
        )
        objective = MultimodalContrastiveLoss({"dna": 3, "protein": 3})
        with self.assertRaisesRegex(ValueError, "non-finite"):
            objective(EncodedAlignmentBatch({"dna_to_protein": pair}))

    def test_rejects_invalid_temperature(self):
        with self.assertRaisesRegex(ValueError, "temperature"):
            MultimodalContrastiveLoss(
                {"dna": 3}, temperature=2.0, max_temperature=1.0
            )

    def test_fixed_temperature_is_not_trainable(self):
        objective = MultimodalContrastiveLoss(
            {"dna": 3, "protein": 3}, learnable_temperature=False
        )
        self.assertFalse(objective.log_temperature.requires_grad)


if __name__ == "__main__":
    unittest.main()
