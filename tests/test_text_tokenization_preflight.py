from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers

from scripts.text_tokenization_preflight import build_preflight_report, count_corpus_tokens


def make_tokenizer() -> Tokenizer:
    tokenizer = Tokenizer(
        models.WordLevel(
            {"[UNK]": 0, "alpha": 1, "beta": 2, "gamma": 3, "delta": 4},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return tokenizer


class TextTokenizationPreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.tokenizer = make_tokenizer()

    def tearDown(self):
        self.temp.cleanup()

    def write(self, name: str, content: str) -> Path:
        path = self.root / name
        path.write_text(content, encoding="utf-8")
        return path

    def test_counts_tokens_with_trainer_document_boundaries(self):
        path = self.write("train.txt", "alpha beta\n\ngamma delta\n")
        result = count_corpus_tokens(self.tokenizer, path, batch_chars=1)
        self.assertEqual(result["documents"], 2)
        self.assertEqual(result["tokens"], 4)
        self.assertEqual(result["min_tokens_per_document"], 2)
        self.assertEqual(result["max_tokens_per_document"], 2)

    def test_counts_trailing_document_without_blank_line(self):
        path = self.write("train.txt", "alpha beta")
        result = count_corpus_tokens(self.tokenizer, path)
        self.assertEqual(result["documents"], 1)
        self.assertEqual(result["tokens"], 2)

    def test_empty_corpus_returns_zero_counts(self):
        path = self.write("empty.txt", "\n  \n")
        result = count_corpus_tokens(self.tokenizer, path)
        self.assertEqual(result["documents"], 0)
        self.assertEqual(result["tokens"], 0)

    def test_report_matches_sliding_window_dataset_length(self):
        train = self.write("train.txt", "alpha beta gamma delta")
        validation = self.write("validation.txt", "alpha beta gamma")
        test = self.write("test.txt", "delta gamma")
        report = build_preflight_report(
            self.tokenizer,
            {"train": train, "validation": validation, "test": test},
            block_size=2,
            batch_size=1,
        )
        self.assertEqual(report["splits"]["train"]["tokens"], 4)
        self.assertEqual(report["splits"]["train"]["blocks"], 2)
        self.assertEqual(report["splits"]["validation"]["tokens"], 3)
        self.assertEqual(report["splits"]["validation"]["blocks"], 1)
        self.assertEqual(
            report["trainer_retained_token_storage"]["bytes_lower_bound"], 56
        )
        self.assertEqual(
            report["all_supplied_splits_token_storage"]["total_tokens"], 9
        )
        self.assertTrue(report["checks"]["test_path_is_distinct"])
        self.assertTrue(report["ready_for_trainer_data_loading"])

    def test_reports_not_ready_when_validation_has_no_full_block(self):
        train = self.write("train.txt", "alpha beta gamma")
        validation = self.write("validation.txt", "alpha")
        report = build_preflight_report(
            self.tokenizer,
            {"train": train, "validation": validation},
            block_size=2,
        )
        self.assertTrue(report["checks"]["train_has_enough_blocks_for_batch_size"])
        self.assertFalse(report["checks"]["validation_has_at_least_one_block"])
        self.assertIsNone(report["checks"]["test_path_is_distinct"])
        self.assertFalse(report["ready_for_trainer_data_loading"])

    def test_rejects_same_file_for_train_and_test(self):
        train = self.write("train.txt", "alpha beta gamma")
        validation = self.write("validation.txt", "alpha beta")
        with self.assertRaisesRegex(ValueError, "path collision"):
            build_preflight_report(
                self.tokenizer,
                {"train": train, "validation": validation, "test": train},
                block_size=2,
            )

    def test_missing_corpus_fails(self):
        with self.assertRaises(FileNotFoundError):
            count_corpus_tokens(self.tokenizer, self.root / "missing.txt")


if __name__ == "__main__":
    unittest.main()
