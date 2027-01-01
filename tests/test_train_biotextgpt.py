from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.train_biotextgpt import (
    load_training_checkpoint,
    save_training_checkpoint,
)
from genome_training.checkpoint import CheckpointManager, CHECKPOINT_FORMAT
from genome_training.state import TrainingState


class BioTextGPTTrainerInfrastructureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.config = {"vocab_size": 32, "d_model": 16, "max_seq_len": 8}
        self.tokenizer = self.root / "tokenizer.json"
        self.tokenizer.write_text('{"test": true}', encoding="utf-8")
        import hashlib
        self.tokenizer_hash = hashlib.sha256(self.tokenizer.read_bytes()).hexdigest()
        self.manager = CheckpointManager(self.root / "checkpoints", modality="text")
        self.model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Linear(16, 2))
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        self.scaler = torch.amp.GradScaler("cuda", enabled=False)
        self.training_config = {"max_steps": 10, "learning_rate": 1e-3}

    def tearDown(self):
        self.temp.cleanup()

    def _save(self, path):
        state = TrainingState(modality="text", global_step=3, best_metric=1.25)
        save_training_checkpoint(
            self.manager, path, 3, 10, self.model, self.optimizer, self.scaler,
            self.config, self.tokenizer, self.tokenizer_hash,
            {"training": self.training_config}, state,
        )
        return state

    def test_saves_unified_checkpoint_and_metadata(self):
        path = self.manager.latest_path
        self._save(path)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.assertEqual(payload["format"], CHECKPOINT_FORMAT)
        self.assertEqual(payload["modality"], "text")
        self.assertEqual(payload["global_step"], 3)
        self.assertEqual(payload["extra"]["tokenizer_sha256"], self.tokenizer_hash)

    def test_loads_unified_checkpoint(self):
        path = self.manager.latest_path
        self._save(path)
        restored_model = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.Linear(16, 2))
        restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
        step, schedule, state = load_training_checkpoint(
            path, self.manager, restored_model, restored_optimizer, self.scaler,
            self.config, self.tokenizer, self.tokenizer_hash, 20, torch.device("cpu"),
        )
        self.assertEqual(step, 3)
        self.assertEqual(schedule, 10)
        self.assertEqual(state.best_metric, 1.25)

    def test_rejects_tokenizer_mismatch(self):
        path = self.manager.latest_path
        self._save(path)
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            load_training_checkpoint(
                path, self.manager, self.model, self.optimizer, self.scaler,
                self.config, self.tokenizer, "0" * 64, 20, torch.device("cpu"),
            )

    def test_loads_legacy_checkpoint(self):
        path = self.root / "legacy.pt"
        torch.save({
            "step": 2,
            "schedule_total_steps": 10,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scaler": {},
            "rng_state": {"python": random.getstate(), "torch": torch.get_rng_state(), "cuda": None},
            "model_config": self.config,
            "tokenizer_path": str(self.tokenizer.resolve()),
            "tokenizer_sha256": self.tokenizer_hash,
            "config": {"training": self.training_config},
        }, path)
        step, schedule, state = load_training_checkpoint(
            path, self.manager, self.model, self.optimizer, self.scaler,
            self.config, self.tokenizer, self.tokenizer_hash, 20, torch.device("cpu"),
        )
        self.assertEqual(step, 2)
        self.assertEqual(schedule, 10)
        self.assertEqual(state.modality, "text")


if __name__ == "__main__":
    unittest.main()
