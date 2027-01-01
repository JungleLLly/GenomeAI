from __future__ import annotations

import unittest

import torch
from torch import nn

from genome_models.alignment import MultimodalAlignmentEncoder
from genome_models.interfaces import EncoderOutput, masked_mean_pool


class FakeEncoder(nn.Module):
    def __init__(self, modality: str, offset: float = 0.0):
        super().__init__()
        self.modality = modality
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.offset = offset

    def encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> EncoderOutput:
        values = input_ids.float().unsqueeze(-1) * self.scale + self.offset
        values = values.expand(-1, -1, 3)
        return EncoderOutput(
            modality=self.modality,
            token_embeddings=values,
            attention_mask=attention_mask,
            pooled_embedding=masked_mean_pool(values, attention_mask),
        )


class MultimodalAlignmentEncoderTests(unittest.TestCase):
    def setUp(self):
        self.encoder = MultimodalAlignmentEncoder({
            "dna": FakeEncoder("dna"),
            "rna": FakeEncoder("rna", 1.0),
            "protein": FakeEncoder("protein", 2.0),
            "text": FakeEncoder("text", 3.0),
        })

    @staticmethod
    def _group(source="dna", target="rna"):
        return {
            "source_modality": source,
            "target_modality": target,
            "source_input_ids": torch.tensor([[1, 2, 0], [3, 0, 0]], dtype=torch.long),
            "source_attention_mask": torch.tensor([[True, True, False], [True, False, False]]),
            "target_input_ids": torch.tensor([[4, 5], [6, 7]], dtype=torch.long),
            "target_attention_mask": torch.tensor([[True, True], [True, True]]),
            "metadata": [{"example_id": "a"}, {"example_id": "b"}],
        }

    def test_routes_both_sides_to_their_own_encoders(self):
        result = self.encoder({"groups": {"dna_to_rna": self._group()}})
        pair = result.groups["dna_to_rna"]
        self.assertEqual(pair.source.modality, "dna")
        self.assertEqual(pair.target.modality, "rna")
        self.assertEqual(tuple(pair.source.token_embeddings.shape), (2, 3, 3))
        self.assertEqual(tuple(pair.target.token_embeddings.shape), (2, 2, 3))
        self.assertEqual(pair.metadata[0]["example_id"], "a")

    def test_supports_multiple_directed_pair_groups(self):
        result = self.encoder({"groups": {
            "dna_to_rna": self._group(),
            "protein_to_text": self._group("protein", "text"),
        }})
        self.assertEqual(result.group_keys, ("dna_to_rna", "protein_to_text"))
        self.assertEqual(result.groups["protein_to_text"].target.modality, "text")

    def test_preserves_gradient_flow_to_encoder_parameters(self):
        result = self.encoder({"groups": {"dna_to_rna": self._group()}})
        loss = result.groups["dna_to_rna"].source.pooled_embedding.sum()
        loss.backward()
        self.assertIsNotNone(self.encoder.encoders["dna"].scale.grad)

    def test_rejects_missing_encoder(self):
        encoder = MultimodalAlignmentEncoder({"dna": FakeEncoder("dna")})
        with self.assertRaisesRegex(ValueError, "target modality"):
            encoder({"groups": {"dna_to_rna": self._group()}})

    def test_rejects_encoder_modality_mismatch(self):
        with self.assertRaisesRegex(ValueError, "declare the same modality"):
            MultimodalAlignmentEncoder({"dna": FakeEncoder("rna")})

    def test_rejects_empty_groups(self):
        with self.assertRaisesRegex(ValueError, "non-empty 'groups'"):
            self.encoder({"groups": {}})

    def test_rejects_invalid_input_rank(self):
        group = self._group()
        group["source_input_ids"] = torch.tensor([1, 2], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "rank-2"):
            self.encoder({"groups": {"dna_to_rna": group}})

    def test_rejects_non_boolean_mask(self):
        group = self._group()
        group["source_attention_mask"] = torch.ones((2, 3), dtype=torch.long)
        with self.assertRaisesRegex(TypeError, "torch.bool"):
            self.encoder({"groups": {"dna_to_rna": group}})

    def test_rejects_all_padding_side(self):
        group = self._group()
        group["target_attention_mask"] = torch.zeros((2, 2), dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "active token"):
            self.encoder({"groups": {"dna_to_rna": group}})

    def test_rejects_metadata_count_mismatch(self):
        group = self._group()
        group["metadata"] = [{"example_id": "only-one"}]
        with self.assertRaisesRegex(ValueError, "metadata"):
            self.encoder({"groups": {"dna_to_rna": group}})


if __name__ == "__main__":
    unittest.main()
