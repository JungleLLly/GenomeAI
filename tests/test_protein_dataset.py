import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from genome_models.protein.dataset import (
    AminoAcidTokenizer,
    ProteinMaskedDataset,
    create_protein_dataloader,
)


class TestAminoAcidTokenizer(unittest.TestCase):
    def setUp(self):
        self.tokenizer = AminoAcidTokenizer()

    def test_vocab_and_residue_round_trip(self):
        sequence = self.tokenizer.RESIDUES
        self.assertEqual(self.tokenizer.vocab_size, 31)
        self.assertEqual(self.tokenizer.decode(self.tokenizer.encode(sequence)), sequence)

    def test_unknown_residue_uses_unk_token(self):
        tokens = self.tokenizer.encode("AC*")
        self.assertEqual(tokens[-1], self.tokenizer.UNK_ID)
        self.assertEqual(self.tokenizer.decode(tokens), "ACX")

    def test_special_tokens_are_not_decoded_as_residues(self):
        self.assertEqual(
            self.tokenizer.decode(
                [self.tokenizer.CLS_ID, self.tokenizer.token_to_id["M"], self.tokenizer.SEP_ID]
            ),
            "M",
        )


class TestProteinMaskedDataset(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "train.jsonl"
        records = [
            {"protein_id": "NP_short", "sequence": "ACDEFGHIK"},
            {"protein_id": "NP_long", "sequence": "ACDEFGHIKLMNPQRSTVWY" * 2},
        ]
        self.path.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )
        self.dataset = ProteinMaskedDataset(
            self.path,
            max_length=16,
            min_window_tokens=1,
            seed=23,
        )

    def tearDown(self):
        self.dataset.close()
        self.temp_dir.cleanup()

    def test_keeps_short_proteins_and_chunks_long_records(self):
        self.assertEqual(len(self.dataset), 4)
        short_sample = self.dataset[0]
        self.assertEqual(int(short_sample["attention_mask"].sum()), 9)
        self.assertGreater((short_sample["labels"] != -100).sum().item(), 0)

    def test_shapes_and_padding_labels(self):
        sample = self.dataset[0]
        self.assertEqual(sample["input_ids"].shape, (16,))
        self.assertEqual(sample["attention_mask"].shape, (16,))
        self.assertEqual(sample["labels"].shape, (16,))
        self.assertTrue(torch.all(sample["labels"][9:] == -100))
        self.assertTrue(torch.all(sample["attention_mask"][9:] == 0))

    def test_masking_is_deterministic_per_epoch(self):
        first = self.dataset[0]
        second = self.dataset[0]
        self.assertTrue(torch.equal(first["input_ids"], second["input_ids"]))
        self.dataset.set_epoch(1)
        third = self.dataset[0]
        self.assertFalse(torch.equal(first["input_ids"], third["input_ids"]))

    def test_dataloader_batch(self):
        loader = create_protein_dataloader(
            self.dataset,
            batch_size=2,
            shuffle=False,
            pin_memory=False,
        )
        batch = next(iter(loader))
        self.assertEqual(batch["input_ids"].shape, (2, 16))
        self.assertEqual(batch["labels"].shape, (2, 16))


if __name__ == "__main__":
    unittest.main(verbosity=2)
