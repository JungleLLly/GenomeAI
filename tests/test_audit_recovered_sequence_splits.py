from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_recovered_sequence_splits import audit_modality, stable_split


def identifier_for(split: str, prefix: str) -> str:
    for index in range(10000):
        candidate = f"{prefix}-{index}"
        if stable_split(candidate, 42) == split:
            return candidate
    raise AssertionError(f"Could not find deterministic {split} identifier")


def record(modality: str, identifier: str, split: str, sequence: str, start: int = 0) -> dict:
    key = "transcript_id" if modality == "rna" else "protein_id"
    end = start + len(sequence)
    return {
        key: identifier,
        "start": start,
        "end": end,
        "length": len(sequence),
        "split": split,
        "sequence": sequence,
        "sha256": hashlib.sha256(sequence.encode("ascii")).hexdigest(),
    }


class RecoveredSplitAuditTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write_splits(self, modality: str, records: dict[str, list[dict]]) -> dict[str, Path]:
        paths = {}
        for split, rows in records.items():
            path = self.root / f"{modality}_{split}.jsonl"
            path.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            paths[split] = path
        return paths

    def test_valid_rna_splits_pass(self) -> None:
        rows = {
            split: [record("rna", identifier_for(split, f"rna-{split}"), split, "ACGU")]
            for split in ("train", "validation", "test")
        }
        result = audit_modality("rna", self.write_splits("rna", rows))
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["summary"]["rows"], 3)

    def test_valid_protein_splits_pass(self) -> None:
        rows = {
            split: [record("protein", identifier_for(split, f"protein-{split}"), split, "MKWV")]
            for split in ("train", "validation", "test")
        }
        result = audit_modality("protein", self.write_splits("protein", rows))
        self.assertEqual(result["status"], "PASS")

    def test_detects_entity_leakage_between_splits(self) -> None:
        identifier = identifier_for("train", "leaked")
        rows = {
            "train": [record("rna", identifier, "train", "ACGU")],
            "validation": [record("rna", identifier, "validation", "GGCA")],
            "test": [record("rna", identifier_for("test", "test"), "test", "UUAA")],
        }
        result = audit_modality("rna", self.write_splits("rna", rows))
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["summary"]["entity_leakage_count"], 1)

    def test_identical_sequence_across_distinct_entities_is_reported_not_failed(self) -> None:
        rows = {
            split: [record("protein", identifier_for(split, f"same-{split}"), split, "MKWV")]
            for split in ("train", "validation", "test")
        }
        result = audit_modality("protein", self.write_splits("protein", rows))
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(
            result["summary"]["identical_sequence_hashes_shared_across_splits"], 1
        )

    def test_detects_hash_and_coordinate_errors(self) -> None:
        row = record("rna", identifier_for("train", "bad"), "train", "ACGU")
        row["sha256"] = "0" * 64
        row["end"] = 99
        rows = {
            "train": [row],
            "validation": [record("rna", identifier_for("validation", "v"), "validation", "ACGU")],
            "test": [record("rna", identifier_for("test", "t"), "test", "ACGU")],
        }
        result = audit_modality("rna", self.write_splits("rna", rows))
        self.assertEqual(result["status"], "FAIL")
        self.assertGreaterEqual(result["splits"]["train"]["sequence_hash_mismatches"], 1)
        self.assertGreaterEqual(result["splits"]["train"]["error_count"], 2)

    def test_detects_duplicate_entity_window(self) -> None:
        identifier = identifier_for("train", "duplicate")
        row = record("rna", identifier, "train", "ACGU")
        rows = {
            "train": [row, dict(row)],
            "validation": [record("rna", identifier_for("validation", "v"), "validation", "ACGU")],
            "test": [record("rna", identifier_for("test", "t"), "test", "ACGU")],
        }
        result = audit_modality("rna", self.write_splits("rna", rows))
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["splits"]["train"]["duplicate_entity_windows"], 1)

    def test_detects_malformed_json_and_blank_lines(self) -> None:
        paths = self.write_splits(
            "rna",
            {
                "train": [record("rna", identifier_for("train", "train"), "train", "ACGU")],
                "validation": [record("rna", identifier_for("validation", "val"), "validation", "ACGU")],
                "test": [record("rna", identifier_for("test", "test"), "test", "ACGU")],
            },
        )
        with paths["train"].open("a", encoding="utf-8") as handle:
            handle.write("{broken json\n\n")
        result = audit_modality("rna", paths)
        self.assertEqual(result["status"], "FAIL")
        self.assertEqual(result["splits"]["train"]["malformed_json"], 1)
        self.assertEqual(result["splits"]["train"]["blank_lines"], 1)


if __name__ == "__main__":
    unittest.main()
