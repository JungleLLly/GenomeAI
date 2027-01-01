from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from scripts.filter_cross_split_content_duplicates import filter_dataset


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def sequence_row(modality: str, record_id: str, sequence: str, split: str) -> dict:
    return {
        "record_id": record_id,
        "modality": modality,
        "sequence": sequence,
        "split": split,
    }


def text_row(record_id: str, text: str, split: str) -> dict:
    # Canonical BioTextRecord serialization has no modality field.
    return {"record_id": record_id, "text": text, "split": split}


class FilterCrossSplitContentDuplicatesTests(unittest.TestCase):
    def test_excludes_all_cross_split_occurrences_and_preserves_within_split_duplicates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "unified_filtered_v2"
            output = root / "unified_filtered_v3"

            write_jsonl(source / "dna.jsonl", [
                sequence_row("dna", "dna-train-a", "ACGT", "train"),
                sequence_row("dna", "dna-train-b", "ACGT", "train"),
                sequence_row("dna", "dna-val", "ACGT", "validation"),
                sequence_row("dna", "dna-test-unique", "TTTT", "test"),
            ])
            write_jsonl(source / "rna.jsonl", [
                sequence_row("rna", "rna-train", "AUGC", "train"),
                sequence_row("rna", "rna-val", "AUGC", "validation"),
                sequence_row("rna", "rna-test", "UUUU", "test"),
            ])
            write_jsonl(source / "protein.jsonl", [
                sequence_row("protein", "protein-train", "MKWV", "train"),
                sequence_row("protein", "protein-test", "MKWV", "test"),
            ])
            write_jsonl(source / "text.jsonl", [
                text_row("text-train", "same text", "train"),
                text_row("text-val", "same text", "validation"),
                text_row("text-test-a", "unique", "test"),
                text_row("text-test-b", "unique", "test"),
            ])

            report = filter_dataset(source, output)

            self.assertEqual(report["verification"]["status"], "PASS")
            self.assertEqual(report["verification"]["cross_split_duplicate_group_count"], 0)
            self.assertEqual(report["audit"]["duplicate_group_count"], 4)
            self.assertEqual(report["audit"]["excluded_record_count"], 9)

            dna = [json.loads(line) for line in (output / "dna.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["record_id"] for row in dna], ["dna-test-unique"])

            rna = [json.loads(line) for line in (output / "rna.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["record_id"] for row in rna], ["rna-test"])

            protein = [json.loads(line) for line in (output / "protein.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(protein, [])

            text = [json.loads(line) for line in (output / "text.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["record_id"] for row in text], ["text-test-a", "text-test-b"])

            groups = [
                json.loads(line)
                for line in (output / "cross_split_duplicate_groups.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(groups), 4)
            self.assertTrue(all(len(group["splits"]) > 1 for group in groups))

    def test_hash_is_exact_utf8_without_case_or_whitespace_normalization(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "input"
            output = root / "output"
            write_jsonl(source / "dna.jsonl", [
                sequence_row("dna", "upper", "ACGT", "train"),
                sequence_row("dna", "lower", "acgt", "validation"),
                sequence_row("dna", "space", "AC GT", "test"),
            ])
            report = filter_dataset(source, output)
            self.assertEqual(report["audit"]["duplicate_group_count"], 0)
            self.assertEqual(report["verification"]["status"], "PASS")
            self.assertEqual(report["outputs"]["dna"]["rows_written"], 3)

    def test_invalid_split_fails_without_publishing_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "input"
            output = root / "output"
            write_jsonl(source / "dna.jsonl", [
                sequence_row("dna", "bad", "ACGT", "dev"),
            ])
            with self.assertRaisesRegex(ValueError, "invalid split"):
                filter_dataset(source, output)
            self.assertFalse(output.exists())

    def test_existing_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "input"
            output = root / "output"
            write_jsonl(source / "dna.jsonl", [
                sequence_row("dna", "one", "ACGT", "train"),
            ])
            output.mkdir()
            marker = output / "keep.txt"
            marker.write_text("preserve", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                filter_dataset(source, output)
            self.assertEqual(marker.read_text(encoding="utf-8"), "preserve")


if __name__ == "__main__":
    unittest.main()
