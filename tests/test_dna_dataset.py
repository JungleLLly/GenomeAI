
import json
import tempfile
import unittest
import random
from pathlib import Path

import torch

from genome_models.dna import dataset
from genome_models.dna.dataset import (
    DNAKmerTokenizer,
    DNAMaskedDataset,
    create_dna_dataloader,
)


class TestDNAKmerTokenizer(unittest.TestCase):

    def setUp(self):
        self.tokenizer = DNAKmerTokenizer(k=6, stride=1)

    def test_vocab_size(self):
        self.assertEqual(self.tokenizer.vocab_size, 4101)

    def test_special_tokens(self):
        self.assertEqual(self.tokenizer.PAD_ID, 0)
        self.assertEqual(self.tokenizer.UNK_ID, 1)
        self.assertEqual(self.tokenizer.MASK_ID, 2)
        self.assertEqual(self.tokenizer.CLS_ID, 3)
        self.assertEqual(self.tokenizer.SEP_ID, 4)

    def test_encode(self):
        tokens = self.tokenizer.encode("ACGTAC")

        self.assertEqual(len(tokens), 1)
        self.assertEqual(
            tokens[0],
            self.tokenizer.kmer_offset + 433,
        )

    def test_decode_kmer(self):
        tokens = self.tokenizer.encode("ACGTAC")

        decoded = self.tokenizer.decode_kmer(tokens[0])

        self.assertEqual(decoded, "ACGTAC")

    def test_overlapping_decode(self):
        sequence = "ACGTACGTACGT"

        tokens = self.tokenizer.encode(sequence)
        decoded = self.tokenizer.decode(tokens)

        self.assertEqual(decoded, sequence)

    def test_unknown_base(self):
        tokens = self.tokenizer.encode("ACGTAN")

        self.assertEqual(tokens[0], self.tokenizer.UNK_ID)

    def test_u_to_t(self):
        dna = self.tokenizer.encode("ACGTAU")
        rna = self.tokenizer.encode("ACGTAT")

        self.assertEqual(dna, rna)

    def test_invalid_kmer_parameters(self):
        with self.assertRaises(ValueError):
            DNAKmerTokenizer(k=0)

        with self.assertRaises(ValueError):
            DNAKmerTokenizer(stride=0)


class TestDNAMaskedDataset(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

        self.jsonl_path = (
            Path(self.temp_dir.name) / "train.jsonl"
        )

        # Deterministic DNA sequence.
        sequence = "ACGT" * 1536

        record = {
            "chromosome": "chr22",
            "start": 0,
            "end": len(sequence),
            "sequence": sequence,
            "split": "train",
        }

        with self.jsonl_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            file.write(json.dumps(record) + "\n")

        self.tokenizer = DNAKmerTokenizer(
            k=6,
            stride=1,
        )

        self.dataset = DNAMaskedDataset(
            jsonl_path=self.jsonl_path,
            tokenizer=self.tokenizer,
            max_length=128,
            mask_probability=0.15,
            mean_span_length=3.0,
            overlap_guard=True,
            min_window_tokens=32,
            seed=42,
        )

    def tearDown(self):
        if hasattr(self, "dataset"):
            self.dataset.close()

        self.temp_dir.cleanup()

    def test_dataset_not_empty(self):
        self.assertGreater(len(self.dataset), 0)

    def test_tensor_shapes(self):
        sample = self.dataset[0]

        self.assertEqual(
            sample["input_ids"].shape,
            (128,),
        )

        self.assertEqual(
            sample["labels"].shape,
            (128,),
        )

        self.assertEqual(
            sample["attention_mask"].shape,
            (128,),
        )

    def test_tensor_dtypes(self):
        sample = self.dataset[0]

        for key in (
            "input_ids",
            "labels",
            "attention_mask",
        ):
            self.assertEqual(
                sample[key].dtype,
                torch.long,
            )

    def test_attention_mask(self):
        sample = self.dataset[0]

        attention = sample["attention_mask"]

        self.assertTrue(
            torch.all((attention == 0) | (attention == 1))
        )

        self.assertGreater(
            attention.sum().item(),
            0,
        )

    def test_mlm_has_targets(self):
        sample = self.dataset[0]

        valid_targets = sample["labels"] != -100

        self.assertGreater(
            valid_targets.sum().item(),
            0,
        )

    def test_unk_is_not_mlm_target(self):
        # Build a sequence containing N bases.
        sequence = ("ACGT" * 100) + ("N" * 20) + ("TGCA" * 100)

        record = {
            "chromosome": "chr22",
            "start": 0,
            "end": len(sequence),
            "sequence": sequence,
            "split": "train",
        }

        path = self.jsonl_path.parent / "unknown.jsonl"

        with path.open("w", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

        dataset = DNAMaskedDataset(
            jsonl_path=path,
            tokenizer=self.tokenizer,
            max_length=256,
            mask_probability=0.15,
            overlap_guard=True,
            min_window_tokens=32,
            seed=42,
        )

        for i in range(len(dataset)):
            sample = dataset[i]

            labels = sample["labels"]

            self.assertFalse(
                torch.any(labels == self.tokenizer.UNK_ID)
            )

    def test_deterministic_masking(self):
        first = self.dataset[0]
        second = self.dataset[0]

        self.assertTrue(
            torch.equal(
                first["input_ids"],
                second["input_ids"],
            )
        )

        self.assertTrue(
            torch.equal(
                first["labels"],
                second["labels"],
            )
        )

    def test_epoch_changes_masking(self):
        first = self.dataset[0]

        self.dataset.set_epoch(1)

        second = self.dataset[0]

        self.assertFalse(
            torch.equal(
                first["input_ids"],
                second["input_ids"],
            )
        )

    def test_overlap_guard_stride_one(self):

        token_ids = [
            self.tokenizer.kmer_offset + i
            for i in range(20)
        ]

        original_sampler = self.dataset._sample_spans

        self.dataset._sample_spans = (
            lambda token_count, rng, eligible_positions=None: [(2, 3)]
        )

        try:
            input_ids, labels = self.dataset._apply_mlm(
                token_ids,
                random.Random(123),
            )
        finally:
            self.dataset._sample_spans = original_sampler

        # Token 2 is the original MLM target.
        self.assertEqual(
            labels[2],
            token_ids[2],
        )

        # Tokens overlapping the target bases must be masked.
        expected_guard = [0, 1, 3, 4, 5, 6, 7]

        for position in expected_guard:
            self.assertEqual(
                input_ids[position],
                self.tokenizer.MASK_ID,
            )

        # Only the original target contributes to MLM loss.
        for position in range(len(labels)):
            if position != 2:
                self.assertEqual(labels[position], -100)

    def test_stride_two(self):
        tokenizer = DNAKmerTokenizer(k=6, stride=2)

        dataset = DNAMaskedDataset(
            jsonl_path=self.jsonl_path,
            tokenizer=tokenizer,
            max_length=128,
            min_window_tokens=32,
        )

        sample = dataset[0]

        self.assertEqual(
            sample["input_ids"].shape,
            (128,),
        )

    def test_overlap_guard_stride_two(self):

        tokenizer = DNAKmerTokenizer(k=6, stride=2)

        dataset = DNAMaskedDataset(
            jsonl_path=self.jsonl_path,
            tokenizer=tokenizer,
            max_length=128,
            min_window_tokens=32,
        )

        token_ids = [
            tokenizer.kmer_offset + i
            for i in range(20)
        ]

        original_sampler = dataset._sample_spans

        dataset._sample_spans = (
            lambda token_count, rng, eligible_positions=None: [(2, 3)]
        )

        try:
            input_ids, labels = dataset._apply_mlm(
                token_ids,
                random.Random(123),
            )
        finally:
            dataset._sample_spans = original_sampler
            dataset.close()

        # Target Token 2 represents bases [4, 10).
        self.assertEqual(labels[2], token_ids[2])

        # Tokens 0, 1, 3, 4 overlap those nucleotide positions.
        expected_guard = [0, 1, 3, 4]

        for position in expected_guard:
            self.assertEqual(
                input_ids[position],
                tokenizer.MASK_ID,
            )

        for position in range(len(labels)):
            if position != 2:
                self.assertEqual(labels[position], -100)


class TestDNADataloader(unittest.TestCase):

    def test_dataloader_batch(self):
        with tempfile.TemporaryDirectory() as temp_dir:

            path = Path(temp_dir) / "train.jsonl"

            sequence = "ACGT" * 512

            record = {
                "chromosome": "chr22",
                "start": 0,
                "end": len(sequence),
                "sequence": sequence,
                "split": "train",
            }

            with path.open("w", encoding="utf-8") as file:
                file.write(json.dumps(record) + "\n")

            tokenizer = DNAKmerTokenizer()

            dataset = DNAMaskedDataset(
                jsonl_path=path,
                tokenizer=tokenizer,
                max_length=128,
                min_window_tokens=32,
            )

            try:
                loader = create_dna_dataloader(
                    dataset,
                    batch_size=2,
                    shuffle=False,
                    num_workers=0,
                    pin_memory=False,
                )

                batch = next(iter(loader))

                self.assertEqual(
                    batch["input_ids"].shape,
                    (2, 128),
                )

                self.assertEqual(
                    batch["labels"].shape,
                    (2, 128),
                )

                self.assertEqual(
                    batch["attention_mask"].shape,
                    (2, 128),
                )
            finally:
                dataset.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)