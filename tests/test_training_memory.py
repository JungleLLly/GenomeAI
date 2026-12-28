from __future__ import annotations

import tempfile
import unittest
from array import array
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts.train_biotextgpt import optimizer_step_with_cpu_offload, tokenize_corpus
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
