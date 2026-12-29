from __future__ import annotations

import tempfile
import unittest
from array import array
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts.train_biotextgpt import (
    load_training_checkpoint,
    optimizer_step_with_cpu_offload,
    save_training_checkpoint,
    sha256_file,
    tokenize_corpus,
)
from src.genomegpt.data import TokenBlockDataset

ROOT = Path(__file__).resolve().parents[1]


class TrainingMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer" / "tokenizer.json"))

    def test_tokenize_corpus_keeps_document_batches_intact(self):
        documents = [
            "Title: first abstract\n\n",
            "Title: second abstract with more words\n\n",
            "Title: final abstract\n",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            corpus = Path(tmp) / "corpus.txt"
            corpus.write_text("".join(documents), encoding="utf-8")
            token_ids = tokenize_corpus(self.tokenizer, corpus, batch_chars=1)

        expected = [
            token_id
            for encoding in self.tokenizer.encode_batch(documents)
            for token_id in encoding.ids
        ]
        self.assertEqual(token_ids.tolist(), expected)

    def test_token_block_dataset_reuses_long_tensor(self):
        token_ids = torch.frombuffer(array("q", range(8)), dtype=torch.long)
        dataset = TokenBlockDataset(token_ids, block_size=4)
        self.assertEqual(dataset.tokens.data_ptr(), token_ids.data_ptr())

    def test_resume_restores_model_optimizer_and_step(self):
        model_config = {"d_model": 2}
        config = {"training": {"max_steps": 80}}
        scaler = torch.amp.GradScaler("cuda", enabled=False)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tokenizer_path = tmp_path / "tokenizer.json"
            tokenizer_path.write_text("test tokenizer", encoding="utf-8")
            tokenizer_hash = sha256_file(tokenizer_path)
            checkpoint_path = tmp_path / "checkpoint.pt"

            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(model.parameters(), foreach=False)
            model(torch.ones(1, 2)).sum().backward()
            optimizer.step()

            save_training_checkpoint(
                checkpoint_path,
                40,
                80,
                model,
                optimizer,
                scaler,
                model_config,
                tokenizer_path.resolve(),
                tokenizer_hash,
                config,
            )

            resumed_model = torch.nn.Linear(2, 1)
            resumed_optimizer = torch.optim.AdamW(
                resumed_model.parameters(),
                foreach=False,
            )
            step, schedule_total_steps = load_training_checkpoint(
                checkpoint_path,
                resumed_model,
                resumed_optimizer,
                scaler,
                model_config,
                tokenizer_path.resolve(),
                tokenizer_hash,
                80,
            )

        self.assertEqual(step, 40)
        self.assertEqual(schedule_total_steps, 80)
        for expected, actual in zip(model.parameters(), resumed_model.parameters()):
            self.assertTrue(torch.equal(expected, actual))
        self.assertTrue(resumed_optimizer.state)
        self.assertTrue(
            all(
                value.device.type == "cpu"
                for state in resumed_optimizer.state.values()
                for value in state.values()
                if isinstance(value, torch.Tensor)
            )
        )

    def test_resume_accepts_legacy_checkpoint_with_original_tokenizer_path(self):
        model_config = {"d_model": 2}
        config = {"training": {"max_steps": 80}}
        scaler = torch.amp.GradScaler("cuda", enabled=False)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tokenizer_path = tmp_path / "tokenizer.json"
            tokenizer_path.write_text("test tokenizer", encoding="utf-8")
            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(model.parameters(), foreach=False)
            checkpoint_path = tmp_path / "legacy.pt"
            torch.save(
                {
                    "step": 40,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "model_config": model_config,
                    "tokenizer_path": str(tokenizer_path.resolve()),
                    "config": config,
                },
                checkpoint_path,
            )

            resumed_model = torch.nn.Linear(2, 1)
            resumed_optimizer = torch.optim.AdamW(
                resumed_model.parameters(),
                foreach=False,
            )
            step, schedule_total_steps = load_training_checkpoint(
                checkpoint_path,
                resumed_model,
                resumed_optimizer,
                scaler,
                model_config,
                tokenizer_path.resolve(),
                sha256_file(tokenizer_path),
                80,
            )

            self.assertEqual(step, 40)
            self.assertEqual(schedule_total_steps, 80)
            with self.assertRaisesRegex(ValueError, "exact tokenizer file path"):
                load_training_checkpoint(
                    checkpoint_path,
                    resumed_model,
                    resumed_optimizer,
                    scaler,
                    model_config,
                    (tmp_path / "other-tokenizer.json").resolve(),
                    sha256_file(tokenizer_path),
                    80,
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for optimizer offload")
    def test_adamw_states_are_offloaded_to_cpu(self):
        model = torch.nn.Linear(4, 2).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
        scaler = torch.amp.GradScaler("cuda", enabled=True)

        loss = model(torch.randn(2, 4, device="cuda")).square().mean()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        optimizer_step_with_cpu_offload(model, optimizer, scaler)

        self.assertTrue(all(parameter.device.type == "cuda" for parameter in model.parameters()))
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
        self.assertTrue(
            all(state["exp_avg"].device.type == "cpu" for state in optimizer.state.values())
        )


if __name__ == "__main__":
    unittest.main()
