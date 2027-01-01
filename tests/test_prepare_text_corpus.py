import json
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_text_corpus import prepare_text_corpus


class PrepareTextCorpusTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "source.jsonl"
        self.output = self.root / "out"

    def tearDown(self):
        self.temp.cleanup()

    def write_records(self, records):
        self.source.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records),
            encoding="utf-8",
        )

    def test_extracts_text_and_preserves_existing_splits(self):
        self.write_records([
            {"split": "train", "text": "Title: Alpha\nAbstract: first"},
            {"split": "validation", "text": "第二篇"},
            {"split": "test", "text": "Third"},
        ])
        report = prepare_text_corpus(self.source, self.output)
        self.assertEqual((self.output / "train.txt").read_text(encoding="utf-8"),
                         "Title: Alpha\nAbstract: first\n\n")
        self.assertEqual((self.output / "validation.txt").read_text(encoding="utf-8"),
                         "第二篇\n\n")
        self.assertEqual((self.output / "test.txt").read_text(encoding="utf-8"), "Third\n\n")
        self.assertEqual(report["total_records"], 3)
        self.assertEqual(report["splits"]["train"]["written_documents"], 1)

    def test_empty_and_missing_text_are_reported_and_skipped(self):
        self.write_records([
            {"split": "train", "text": "  "},
            {"split": "train"},
        ])
        report = prepare_text_corpus(self.source, self.output)
        self.assertEqual((self.output / "train.txt").read_text(encoding="utf-8"), "")
        self.assertEqual(report["splits"]["train"]["empty_text"], 1)
        self.assertEqual(report["splits"]["train"]["missing_or_non_string_text"], 1)

    def test_unknown_split_fails_closed(self):
        self.write_records([{"split": "dev", "text": "Do not silently reassign"}])
        with self.assertRaisesRegex(ValueError, "Invalid or missing split"):
            prepare_text_corpus(self.source, self.output)
        self.assertFalse((self.output / "train.txt").exists())

    def test_existing_outputs_require_overwrite(self):
        self.write_records([{"split": "train", "text": "hello"}])
        prepare_text_corpus(self.source, self.output)
        with self.assertRaises(FileExistsError):
            prepare_text_corpus(self.source, self.output)
        prepare_text_corpus(self.source, self.output, overwrite=True)

    def test_invalid_json_reports_line_number(self):
        self.source.write_text('{"split":"train","text":"ok"}\n{bad json}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "line 2"):
            prepare_text_corpus(self.source, self.output)


if __name__ == "__main__":
    unittest.main()
