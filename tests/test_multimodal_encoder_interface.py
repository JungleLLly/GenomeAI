from __future__ import annotations

import unittest

import torch

from genome_models.dna.config import DNAConfig
from genome_models.dna.model import DNATransformer
from genome_models.protein.config import ProteinConfig
from genome_models.protein.model import ProteinTransformer
from genome_models.rna.config import RNAConfig
from genome_models.rna.model import RNATransformer
from genome_models.interfaces import (
    DNAEncoderAdapter,
    EncoderOutput,
    ProteinEncoderAdapter,
    RNAEncoderAdapter,
    TextEncoderAdapter,
    masked_mean_pool,
)
from src.genomegpt.model import BioTextGPT


class MultimodalEncoderInterfaceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.dna = DNATransformer(DNAConfig(
            vocab_size=21, kmer_size=2, max_length=16, d_model=16,
            num_layers=1, num_heads=4, dim_feedforward=32, dropout=0.0,
        )).eval()
        self.rna = RNATransformer(RNAConfig(
            vocab_size=21, kmer_size=2, max_length=16, d_model=16,
            num_layers=1, num_heads=4, dim_feedforward=32, dropout=0.0,
        )).eval()
        self.protein = ProteinTransformer(ProteinConfig(
            max_length=16, d_model=16, num_layers=1, num_heads=4,
            dim_feedforward=32, dropout=0.0,
        )).eval()
        self.text = BioTextGPT(
            vocab_size=64, max_seq_len=16, d_model=16, n_layers=1,
            n_heads=4, dropout=0.0,
        ).eval()

    def test_all_modalities_return_common_shapes(self):
        cases = [
            (DNAEncoderAdapter(self.dna, 0), torch.tensor([[3, 5, 6, 0]]), "dna"),
            (RNAEncoderAdapter(self.rna, 0), torch.tensor([[3, 5, 6, 0]]), "rna"),
            (ProteinEncoderAdapter(self.protein, 0), torch.tensor([[3, 5, 6, 0]]), "protein"),
            (TextEncoderAdapter(self.text, 0), torch.tensor([[3, 5, 6, 0]]), "text"),
        ]
        for adapter, ids, modality in cases:
            with self.subTest(modality=modality):
                output = adapter.encode(ids)
                self.assertIsInstance(output, EncoderOutput)
                self.assertEqual(output.modality, modality)
                self.assertEqual(tuple(output.token_embeddings.shape), (1, 4, 16))
                self.assertEqual(tuple(output.pooled_embedding.shape), (1, 16))
                self.assertEqual(output.attention_mask.tolist(), [[True, True, True, False]])

    def test_masked_mean_pool_ignores_padding(self):
        values = torch.tensor([[[1.0, 3.0], [3.0, 5.0], [100.0, 100.0]]])
        mask = torch.tensor([[True, True, False]])
        pooled = masked_mean_pool(values, mask)
        torch.testing.assert_close(pooled, torch.tensor([[2.0, 4.0]]))

    def test_encoder_output_rejects_invalid_mask_shape(self):
        with self.assertRaises(ValueError):
            EncoderOutput(
                modality="dna",
                token_embeddings=torch.zeros(2, 4, 8),
                attention_mask=torch.ones(2, 3, dtype=torch.bool),
                pooled_embedding=torch.zeros(2, 8),
            )

    def test_encoder_output_requires_boolean_mask(self):
        with self.assertRaises(TypeError):
            EncoderOutput(
                modality="dna",
                token_embeddings=torch.zeros(1, 4, 8),
                attention_mask=torch.ones(1, 4),
                pooled_embedding=torch.zeros(1, 8),
            )

    def test_adapter_rejects_empty_sequence(self):
        adapter = DNAEncoderAdapter(self.dna, pad_token_id=0)
        with self.assertRaises(ValueError):
            adapter.encode(torch.zeros((1, 4), dtype=torch.long))

    def test_adapter_rejects_bad_input_rank(self):
        adapter = DNAEncoderAdapter(self.dna, pad_token_id=0)
        with self.assertRaises(ValueError):
            adapter.encode(torch.ones((4,), dtype=torch.long))

    def test_text_encoder_keeps_causal_lm_forward_contract(self):
        ids = torch.tensor([[3, 5, 6]])
        logits, loss = self.text(ids, targets=ids)
        encoded = self.text.encode(ids)
        self.assertEqual(tuple(logits.shape), (1, 3, 64))
        self.assertIsNotNone(loss)
        self.assertEqual(tuple(encoded.shape), (1, 3, 16))


if __name__ == "__main__":
    unittest.main()
