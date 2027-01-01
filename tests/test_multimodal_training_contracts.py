from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from genome_models.dna.config import DNAConfig
from genome_models.dna.dataset import (
    DNAKmerTokenizer,
    DNAMaskedDataset,
    create_dna_dataloader,
)
from genome_models.dna.model import DNATransformer
from genome_models.rna.config import RNAConfig
from genome_models.rna.dataset import (
    RNAKmerTokenizer,
    RNAMaskedDataset,
    create_rna_dataloader,
)
from genome_models.rna.model import RNATransformer
from genome_models.protein.config import ProteinConfig
from genome_models.protein.dataset import (
    AminoAcidTokenizer,
    ProteinMaskedDataset,
    create_protein_dataloader,
)
from genome_models.protein.model import ProteinTransformer
from genomegpt.data import TokenBlockDataset
from genomegpt.model import BioTextGPT


class TestIndependentModalityTrainingContracts(unittest.TestCase):
    """CPU-only integration checks for the four existing modality pipelines."""

    def setUp(self) -> None:
        torch.manual_seed(7)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_record(self, name: str, sequence: str) -> Path:
        path = self.root / name
        record = {"sequence": sequence, "split": "train"}
        path.write_text(
            json.dumps(record, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return path

    def _assert_mlm_batch_and_model(self, batch, model, vocab_size: int) -> None:
        self.assertEqual(
            set(batch),
            {"input_ids", "labels", "attention_mask"},
        )
        input_ids = batch["input_ids"]
        labels = batch["labels"]
        attention_mask = batch["attention_mask"]
        self.assertEqual(input_ids.dtype, torch.long)
        self.assertEqual(labels.dtype, torch.long)
        self.assertEqual(attention_mask.dtype, torch.long)
        self.assertEqual(input_ids.shape, labels.shape)
        self.assertEqual(input_ids.shape, attention_mask.shape)
        self.assertEqual(input_ids.ndim, 2)
        self.assertTrue(torch.all((attention_mask == 0) | (attention_mask == 1)))
        self.assertTrue(torch.any(labels != -100).item())
        self.assertGreaterEqual(input_ids.min().item(), 0)
        self.assertLess(input_ids.max().item(), vocab_size)

        model.train()
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
        self.assertEqual(
            outputs["logits"].shape,
            (*input_ids.shape, vocab_size),
        )
        self.assertIsNotNone(outputs["loss"])
        self.assertTrue(torch.isfinite(outputs["loss"]).item())
        outputs["loss"].backward()
        self.assertTrue(
            any(parameter.grad is not None for parameter in model.parameters())
        )

    def test_dna_tokenizer_dataset_dataloader_and_model_contract(self) -> None:
        tokenizer = DNAKmerTokenizer(k=3, stride=1)
        sequence = "ACGT" * 40
        self.assertEqual(len(tokenizer.encode(sequence)), len(sequence) - 2)
        self.assertEqual(tokenizer.vocab_size, 69)

        path = self._write_record("dna.jsonl", sequence)
        dataset = DNAMaskedDataset(
            path,
            tokenizer=tokenizer,
            max_length=16,
            min_window_tokens=8,
            seed=7,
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
            config = DNAConfig(
                vocab_size=tokenizer.vocab_size,
                kmer_size=3,
                stride=1,
                max_length=16,
                d_model=16,
                num_layers=1,
                num_heads=4,
                dim_feedforward=32,
                dropout=0.0,
            )
            self._assert_mlm_batch_and_model(
                batch,
                DNATransformer(config),
                tokenizer.vocab_size,
            )
        finally:
            dataset.close()

    def test_rna_tokenizer_dataset_dataloader_and_model_contract(self) -> None:
        tokenizer = RNAKmerTokenizer(k=3, stride=1)
        sequence = "ACGU" * 40
        self.assertEqual(len(tokenizer.encode(sequence)), len(sequence) - 2)
        self.assertEqual(tokenizer.vocab_size, 69)

        path = self._write_record("rna.jsonl", sequence)
        dataset = RNAMaskedDataset(
            path,
            tokenizer=tokenizer,
            max_length=16,
            min_window_tokens=8,
            seed=7,
        )
        try:
            loader = create_rna_dataloader(
                dataset,
                batch_size=2,
                shuffle=False,
                num_workers=0,
                pin_memory=False,
            )
            batch = next(iter(loader))
            config = RNAConfig(
                vocab_size=tokenizer.vocab_size,
                kmer_size=3,
                stride=1,
                max_length=16,
                d_model=16,
                num_layers=1,
                num_heads=4,
                dim_feedforward=32,
                dropout=0.0,
            )
            self._assert_mlm_batch_and_model(
                batch,
                RNATransformer(config),
                tokenizer.vocab_size,
            )
        finally:
            dataset.close()

    def test_protein_tokenizer_dataset_dataloader_and_model_contract(self) -> None:
        tokenizer = AminoAcidTokenizer()
        sequence = "ACDEFGHIKLMNPQRSTVWYBZJXUO" * 4
        self.assertEqual(len(tokenizer.encode(sequence)), len(sequence))
        self.assertEqual(tokenizer.vocab_size, 31)

        path = self._write_record("protein.jsonl", sequence)
        dataset = ProteinMaskedDataset(
            path,
            tokenizer=tokenizer,
            max_length=16,
            min_window_tokens=8,
            seed=7,
        )
        try:
            loader = create_protein_dataloader(
                dataset,
                batch_size=2,
                shuffle=False,
                num_workers=0,
                pin_memory=False,
            )
            batch = next(iter(loader))
            config = ProteinConfig(
                max_length=16,
                d_model=16,
                num_layers=1,
                num_heads=4,
                dim_feedforward=32,
                dropout=0.0,
            )
            self._assert_mlm_batch_and_model(
                batch,
                ProteinTransformer(config),
                tokenizer.vocab_size,
            )
        finally:
            dataset.close()

    def test_text_bpe_token_block_dataset_and_causal_model_contract(self) -> None:
        tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        trainer = trainers.BpeTrainer(
            vocab_size=64,
            special_tokens=["[UNK]"],
        )
        tokenizer.train_from_iterator(
            [
                "genome sequence biology dna rna protein",
                "gene expression and molecular biology",
            ] * 8,
            trainer=trainer,
        )
        tokenizer_path = self.root / "text_tokenizer.json"
        tokenizer.save(str(tokenizer_path))
        loaded_tokenizer = Tokenizer.from_file(str(tokenizer_path))
        token_ids = loaded_tokenizer.encode(
            "genome sequence biology dna rna protein " * 4
        ).ids
        self.assertGreater(len(token_ids), 8)

        dataset = TokenBlockDataset(token_ids, block_size=8)
        self.assertGreater(len(dataset), 0)
        input_ids, targets = dataset[0]
        self.assertEqual(input_ids.shape, (8,))
        self.assertEqual(targets.shape, (8,))
        self.assertTrue(torch.equal(input_ids[1:], targets[:-1]))

        model = BioTextGPT(
            vocab_size=loaded_tokenizer.get_vocab_size(),
            max_seq_len=8,
            d_model=16,
            n_layers=1,
            n_heads=4,
            dropout=0.0,
        )
        model.train()
        logits, loss = model(
            input_ids.unsqueeze(0),
            targets.unsqueeze(0),
        )
        self.assertEqual(
            logits.shape,
            (1, 8, loaded_tokenizer.get_vocab_size()),
        )
        self.assertIsNotNone(loss)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertTrue(
            any(parameter.grad is not None for parameter in model.parameters())
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
