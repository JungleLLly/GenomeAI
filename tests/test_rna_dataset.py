import json
import tempfile
import unittest
from pathlib import Path

from genome_models.rna.dataset import (
    RNAKmerTokenizer,
    RNAMaskedDataset,
)


class TestRNAKmerTokenizer(unittest.TestCase):
    def setUp(self):
        self.tokenizer = RNAKmerTokenizer(k=6, stride=1)

    def test_vocab_size(self):
        self.assertEqual(self.tokenizer.vocab_size, 4101)

    def test_t_and_u_are_equivalent(self):
        t_tokens = self.tokenizer.encode("ACGTAC")
        u_tokens = self.tokenizer.encode("ACGUAC")
        self.assertEqual(t_tokens, u_tokens)

    def test_decode_round_trip(self):
        sequence = "ACGUACGUACGU"
        tokens = self.tokenizer.encode(sequence)
        self.assertEqual(self.tokenizer.decode(tokens), sequence)

    def test_unknown_base(self):
        tokens = self.tokenizer.encode("ACGUAN")
        self.assertEqual(tokens[0], self.tokenizer.UNK_ID)


class TestRNAMaskedDataset(unittest.TestCase):
    def test_rna_dataset_window(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "train.jsonl"
            record = {
                "transcript_id": "NM_000001",
                "gene_id": "1",
                "sequence": "ACGU" * 512,
                "split": "train",
            }
            path.write_text(json.dumps(record) + "\n", encoding="utf-8")
            dataset = RNAMaskedDataset(
                path,
                max_length=128,
                min_window_tokens=32,
            )
            try:
                sample = dataset[0]
                self.assertEqual(sample["input_ids"].shape, (128,))
                self.assertEqual(sample["labels"].shape, (128,))
                self.assertEqual(sample["attention_mask"].shape, (128,))
                self.assertGreater((sample["labels"] != -100).sum().item(), 0)
            finally:
                dataset.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
