from __future__ import annotations
import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
from genome_models.interfaces import DNAEncoderAdapter
from genome_models.alignment import MultimodalAlignmentEncoder
from genome_models.contrastive import MultimodalContrastiveLoss
from genome_training.multimodal_alignment import AlignmentTrainingConfig, MultimodalAlignmentTrainer

class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 4)
        self.dropout = nn.Dropout(0.5)
    def encode(self, input_ids, attention_mask=None):
        return self.dropout(self.embedding(input_ids))

class PretrainedFusionTrainingTests(unittest.TestCase):
    def make_trainer(self, freeze):
        model = TinyEncoder()
        adapter = DNAEncoderAdapter(model, pad_token_id=0)
        encoder = MultimodalAlignmentEncoder({"dna": adapter})
        objective = MultimodalContrastiveLoss({"dna": 4}, projection_dim=2)
        config = AlignmentTrainingConfig(device="cpu", precision="fp32", freeze_encoders=freeze, grad_accumulation_steps=1)
        return model, MultimodalAlignmentTrainer(encoder, objective, config=config)

    def test_frozen_encoder_stays_eval_and_is_not_optimized(self):
        model, trainer = self.make_trainer(True)
        trainer._mode(True)
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        optimized = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
        self.assertTrue(all(id(p) not in optimized for p in model.parameters()))

    def test_unfrozen_encoder_trains(self):
        model, trainer = self.make_trainer(False)
        trainer._mode(True)
        self.assertTrue(model.training)
        self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_cpu_progress_memory_suffix_is_empty(self):
        _, trainer = self.make_trainer(True)
        self.assertEqual(trainer._cuda_memory(), "")

    def test_checkpoint_restores_mid_epoch_batch_cursor(self):
        _, trainer = self.make_trainer(True)
        trainer._make_scheduler(5)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "latest.pt"
            trainer.save_checkpoint(path, next_epoch=3, next_batch_index=7)
            _, resumed = self.make_trainer(True)
            resumed._make_scheduler(5)
            resumed.load_checkpoint(path)
            self.assertEqual(resumed.start_epoch, 3)
            self.assertEqual(resumed.resume_batch_index, 7)

if __name__ == "__main__":
    unittest.main()
