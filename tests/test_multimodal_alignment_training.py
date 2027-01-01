from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from genome_models.alignment import MultimodalAlignmentEncoder
from genome_models.contrastive import MultimodalContrastiveLoss
from genome_models.interfaces import DNAEncoderAdapter, ProteinEncoderAdapter
from genome_training.multimodal_alignment import AlignmentTrainingConfig, MultimodalAlignmentTrainer


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 8)

    def encode(self, input_ids, attention_mask=None):
        return self.embedding(input_ids)


def batch(n=4):
    ids = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8]])[:n]
    return {"groups": {"dna_to_protein": {
        "source_modality": "dna", "target_modality": "protein",
        "source_input_ids": ids, "source_attention_mask": torch.ones_like(ids, dtype=torch.bool),
        "target_input_ids": ids.clone(), "target_attention_mask": torch.ones_like(ids, dtype=torch.bool),
        "metadata": tuple({"example_id": str(i)} for i in range(n)),
    }}}


def make_trainer():
    dna, protein = TinyEncoder(), TinyEncoder()
    encoder = MultimodalAlignmentEncoder({
        "dna": DNAEncoderAdapter(dna), "protein": ProteinEncoderAdapter(protein)
    })
    loss = MultimodalContrastiveLoss({"dna": 8, "protein": 8}, projection_dim=8)
    trainer = MultimodalAlignmentTrainer(
        encoder, loss,
        config=AlignmentTrainingConfig(
            learning_rate=1e-3, grad_accumulation_steps=1,
            precision="fp32", device="cpu", scheduler="constant"
        ),
    )
    return trainer, dna


class AlignmentTrainerTests(unittest.TestCase):
    def test_training_and_validation_metrics_and_checkpoint(self):
        trainer, dna = make_trainer()
        before = dna.embedding.weight.detach().clone()
        with tempfile.TemporaryDirectory() as tmp:
            history = trainer.fit([batch(), batch()], [batch()], epochs=1, checkpoint_dir=tmp)
            self.assertEqual(trainer.global_step, 2)
            self.assertTrue((Path(tmp) / "latest.pt").is_file())
            self.assertTrue((Path(tmp) / "metrics.jsonl").is_file())
        self.assertFalse(torch.equal(before, dna.embedding.weight.detach()))
        self.assertIn("recall_at_1", history[0]["validation"])

    def test_checkpoint_resume_progress(self):
        trainer, _ = make_trainer()
        with tempfile.TemporaryDirectory() as tmp:
            trainer._make_scheduler(3)
            path = trainer.save_checkpoint(Path(tmp) / "state.pt", next_epoch=1)
            restored, _ = make_trainer()
            restored._make_scheduler(3)
            restored.load_checkpoint(path)
            self.assertEqual(restored.start_epoch, 1)

    def test_singleton_group_is_ignored(self):
        trainer, _ = make_trainer()
        encoded = trainer.alignment_encoder(batch(1))
        self.assertEqual(trainer._usable(encoded).groups, {})

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            AlignmentTrainingConfig(grad_accumulation_steps=0)
        with self.assertRaises(ValueError):
            AlignmentTrainingConfig(scheduler="bad")

    def test_validation_rejects_only_singletons(self):
        trainer, _ = make_trainer()
        with self.assertRaises(ValueError):
            trainer.evaluate([batch(1)])


if __name__ == "__main__":
    unittest.main()
