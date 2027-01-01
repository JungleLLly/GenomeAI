from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
import unittest

import torch

from genome_training import (
    CheckpointCompatibilityError,
    CheckpointManager,
    TrainingEventLogger,
    TrainingState,
    capture_rng_state,
    config_fingerprint,
    restore_rng_state,
)


class UnifiedTrainingInfrastructureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.model_config = {"hidden_size": 16, "layers": 2, "vocab_size": 31}
        self.training_config = {"learning_rate": 1e-3, "batch_size": 2}
        self.model = torch.nn.Linear(4, 2)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        self.manager = CheckpointManager(self.root / "checkpoints", "protein")
        self.state = TrainingState(
            modality="protein",
            global_step=7,
            epoch=2,
            micro_step=3,
            best_metric=1.25,
            best_metric_name="validation_loss",
            run_id="test-run",
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_training_state_round_trip(self):
        self.assertEqual(TrainingState.from_dict(self.state.to_dict()), self.state)

    def test_config_fingerprint_is_order_independent(self):
        self.assertEqual(
            config_fingerprint({"a": 1, "b": 2}),
            config_fingerprint({"b": 2, "a": 1}),
        )

    def test_save_and_load_model_and_optimizer(self):
        path = self.manager.save(
            model=self.model,
            optimizer=self.optimizer,
            state=self.state,
            model_config=self.model_config,
            training_config=self.training_config,
        )
        expected = {key: value.detach().clone() for key, value in self.model.state_dict().items()}
        with torch.no_grad():
            for parameter in self.model.parameters():
                parameter.zero_()

        restored, metadata = self.manager.load(
            path,
            model=self.model,
            optimizer=self.optimizer,
            expected_model_config=self.model_config,
            restore_rng=False,
        )
        self.assertEqual(restored, self.state)
        self.assertEqual(metadata["training_config"], self.training_config)
        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(value, expected[key]))

    def test_rejects_wrong_modality(self):
        path = self.manager.save(
            model=self.model,
            state=self.state,
            model_config=self.model_config,
            training_config=self.training_config,
        )
        wrong_manager = CheckpointManager(self.root / "checkpoints", "dna")
        with self.assertRaises(CheckpointCompatibilityError):
            wrong_manager.load(path, model=self.model, restore_rng=False)

    def test_rejects_incompatible_model_config(self):
        path = self.manager.save(
            model=self.model,
            state=self.state,
            model_config=self.model_config,
            training_config=self.training_config,
        )
        with self.assertRaises(CheckpointCompatibilityError):
            self.manager.load(
                path,
                model=self.model,
                expected_model_config={"hidden_size": 32},
                restore_rng=False,
            )

    def test_rejects_legacy_checkpoint_without_implicit_migration(self):
        path = self.root / "legacy.pt"
        torch.save({"model_state_dict": self.model.state_dict()}, path)
        with self.assertRaises(CheckpointCompatibilityError):
            self.manager.load(path, model=self.model, restore_rng=False)

    def test_rng_state_restores_python_and_torch(self):
        random.seed(123)
        torch.manual_seed(456)
        state = capture_rng_state()
        expected_python = random.random()
        expected_torch = torch.rand(1)
        restore_rng_state(state)
        self.assertEqual(random.random(), expected_python)
        self.assertTrue(torch.equal(torch.rand(1), expected_torch))

    def test_event_logger_appends_and_normalizes_non_finite_metrics(self):
        path = self.root / "logs" / "train.jsonl"
        logger = TrainingEventLogger(path, "protein")
        logger.log("train", step=1, metrics={"loss": 0.5, "overflow": float("inf")})
        resumed = TrainingEventLogger(path, "protein", resume=True)
        resumed.log("validation", step=1, metrics={"loss": 0.4})
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertIsNone(rows[0]["metrics"]["overflow"])
        self.assertEqual(rows[1]["event"], "validation")

    def test_logger_new_run_clears_previous_file(self):
        path = self.root / "train.jsonl"
        path.write_text("old\n", encoding="utf-8")
        TrainingEventLogger(path, "dna", resume=False)
        self.assertEqual(path.read_text(encoding="utf-8"), "")


if __name__ == "__main__":
    unittest.main()
