from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_multimodal_training_data import audit_modality, build_report


def sequence_record(record_id: str, modality: str, sequence: str, split: str) -> dict:
    return {
        "record_id": record_id,
        "modality": modality,
        "entity": {"entity_type": modality, "entity_id": f"entity:{record_id}"},
        "sequence": sequence,
        "sequence_metadata": {"length": len(sequence)},
        "split": split,
    }


def text_record(record_id: str, text: str, split: str) -> dict:
    return {"record_id": record_id, "text": text, "split": split}


class TestMultimodalTrainingDataAudit(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write_jsonl(self, name: str, rows: list[dict]) -> Path:
        path = self.root / name
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )
        return path

    def test_valid_sequence_records_and_length_summary(self) -> None:
        path = self.write_jsonl("dna.jsonl", [
            sequence_record("dna:1", "dna", "ACGT", "train"),
            sequence_record("dna:2", "dna", "ACGTA", "validation"),
        ])
        result = audit_modality(path, "dna")
        self.assertEqual(result["rows"], 2)
        self.assertEqual(result["valid_rows"], 2)
        self.assertEqual(result["invalid_rows"], 0)
        self.assertEqual(result["length"]["summary"]["min"], 4)
        self.assertEqual(result["length"]["summary"]["max"], 5)

    def test_invalid_alphabet_and_metadata_length_are_reported(self) -> None:
        row = sequence_record("rna:1", "rna", "ACTZ", "train")
        row["sequence_metadata"]["length"] = 99
        path = self.write_jsonl("rna.jsonl", [row])
        result = audit_modality(path, "rna")
        self.assertEqual(result["invalid_rows"], 1)
        issue = result["issues"][0]
        self.assertIn("sequence_length_mismatch", issue)
        self.assertIn("invalid_symbols", issue)

    def test_duplicate_record_ids_and_cross_split_content_are_reported(self) -> None:
        path = self.write_jsonl("protein.jsonl", [
            sequence_record("protein:1", "protein", "MKWV", "train"),
            sequence_record("protein:1", "protein", "MKWV", "validation"),
            sequence_record("protein:2", "protein", "ACDE", "validation"),
        ])
        result = audit_modality(path, "protein")
        self.assertEqual(result["duplicate_record_id_count"], 1)
        self.assertEqual(result["cross_split_content_duplicate_count"], 1)

    def test_unhashable_and_non_string_split_values_are_reported(self) -> None:
        invalid_splits = [
            ["train"],
            {"name": "train"},
            None,
            123,
        ]
        for index, split in enumerate(invalid_splits):
            with self.subTest(split=split):
                row = text_record(f"text:invalid-split:{index}", "sample text", "train")
                row["split"] = split
                path = self.write_jsonl(f"text-invalid-split-{index}.jsonl", [row])

                result = audit_modality(path, "text")

                self.assertEqual(result["rows"], 1)
                self.assertEqual(result["valid_rows"], 0)
                self.assertEqual(result["invalid_rows"], 1)
                self.assertEqual(result["split_counts"]["missing_or_invalid"], 1)
                self.assertIn("invalid_split", result["issues"][0])

    def test_invalid_json_line_is_counted_without_aborting(self) -> None:
        path = self.root / "text.jsonl"
        path.write_text(
            json.dumps(text_record("text:1", "hello", "train")) + "\n{bad json\n",
            encoding="utf-8",
        )
        result = audit_modality(path, "text")
        self.assertEqual(result["rows"], 2)
        self.assertEqual(result["valid_rows"], 1)
        self.assertEqual(result["invalid_rows"], 1)
        self.assertIn("invalid_json", result["issues"][0])

    def test_build_report_requires_train_and_validation_for_each_modality(self) -> None:
        paths = {
            "dna": self.write_jsonl("dna.jsonl", [
                sequence_record("dna:1", "dna", "ACGT", "train"),
                sequence_record("dna:2", "dna", "ACGT", "validation"),
            ]),
            "rna": self.write_jsonl("rna.jsonl", [
                sequence_record("rna:1", "rna", "ACGU", "train"),
            ]),
            "protein": self.write_jsonl("protein.jsonl", [
                sequence_record("protein:1", "protein", "MKWV", "train"),
                sequence_record("protein:2", "protein", "ACDE", "validation"),
            ]),
            "text": self.write_jsonl("text.jsonl", [
                text_record("text:1", "training text", "train"),
                text_record("text:2", "validation text", "validation"),
            ]),
        }
        report = build_report(paths)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("rna_validation_split_empty", report["blockers"])
        self.assertFalse(report["scope"]["gpu_or_model_loaded"])
        self.assertFalse(report["scope"]["cross_modal_alignment_required"])

    def test_missing_file_is_a_blocker_not_a_traceback(self) -> None:
        paths = {
            modality: self.root / f"{modality}.jsonl"
            for modality in ("dna", "rna", "protein", "text")
        }
        report = build_report(paths)
        self.assertEqual(report["status"], "blocked")
        self.assertIn("dna_file_missing", report["blockers"])


if __name__ == "__main__":
    unittest.main()
