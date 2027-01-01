from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.filter_cross_split_training_data import filter_modality, stable_split


def identifier_for(split: str, prefix: str) -> str:
    for index in range(100000):
        candidate = f"{prefix}-{index}"
        if stable_split(candidate, 42) == split:
            return candidate
    raise AssertionError(f"Could not generate identifier for {split}")


def window(modality: str, entity_id: str, split: str, sequence: str,
           start: int = 0, gene_id: str = "gene-1") -> dict:
    key = "transcript_id" if modality == "rna" else "protein_id"
    return {
        key: entity_id, "gene_id": gene_id, "gene_name": "GENE1",
        "header": f"{entity_id} gene_id={gene_id}",
        "start": start, "end": start + len(sequence), "length": len(sequence),
        "split": split, "sequence": sequence,
        "sha256": hashlib.sha256(sequence.encode("ascii")).hexdigest(),
    }


class CrossSplitTrainingFilterTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write_inputs(self, modality: str, rows: dict[str, list[dict]]) -> dict[str, Path]:
        paths = {}
        for split, records in rows.items():
            path = self.root / f"{modality}_{split}.jsonl"
            path.write_text("".join(json.dumps(item) + "\n" for item in records),
                            encoding="utf-8")
            paths[split] = path
        return paths

    def run_filter(self, modality: str, rows: dict[str, list[dict]]) -> dict:
        return filter_modality(
            modality, self.write_inputs(modality, rows),
            self.root / f"{modality}_filtered", seed=42, overwrite=False,
        )

    def test_train_wins_over_validation_and_test_exact_full_sequence(self) -> None:
        sequence = "ACGUACGU"
        rows = {
            "train": [window("rna", identifier_for("train", "tr"), "train", sequence)],
            "validation": [window("rna", identifier_for("validation", "va"), "validation", sequence)],
            "test": [window("rna", identifier_for("test", "te"), "test", sequence)],
        }
        report = self.run_filter("rna", rows)
        self.assertEqual(report["summary"]["entities_kept"],
                         {"train": 1, "validation": 0, "test": 0})
        self.assertEqual(report["summary"]["rows_written"], 1)
        self.assertEqual(report["status"], "PASS")

    def test_rna_overlapping_windows_are_reconstructed_before_hashing(self) -> None:
        full = "ACGUACGUAA"
        entity = identifier_for("train", "rna")
        rows = {
            "train": [
                window("rna", entity, "train", full[:6], 0),
                window("rna", entity, "train", full[4:], 4),
            ],
            "validation": [window("rna", identifier_for("validation", "va"), "validation", "GGGG")],
            "test": [window("rna", identifier_for("test", "te"), "test", "UUUU")],
        }
        report = self.run_filter("rna", rows)
        self.assertEqual(report["summary"]["entities_kept"]["train"], 1)
        self.assertEqual(report["summary"]["rows_written"], 4)

    def test_rna_final_fully_contained_stride_window_is_accepted(self) -> None:
        # Mirrors prepare_rna.py defaults for a 6144-nt transcript:
        # [0,4096), [2048,6144), [4096,6144).
        full = ("ACGU" * 1536)
        entity = identifier_for("train", "rna-contained")
        rows = {
            "train": [
                window("rna", entity, "train", full[0:4096], 0),
                window("rna", entity, "train", full[2048:6144], 2048),
                window("rna", entity, "train", full[4096:6144], 4096),
            ],
            "validation": [window("rna", identifier_for("validation", "va"), "validation", "GGGG")],
            "test": [window("rna", identifier_for("test", "te"), "test", "UUUU")],
        }
        report = self.run_filter("rna", rows)
        self.assertEqual(report["summary"]["entities_kept"]["train"], 1)
        self.assertEqual(report["summary"]["rows_written"], 5)
        self.assertEqual(report["status"], "PASS")

    def test_conflicting_fully_contained_rna_window_excludes_entity(self) -> None:
        first = "ACGU" * 1024
        contained = list(first[2048:4096])
        contained[10] = "A" if contained[10] != "A" else "C"
        bad_window = "".join(contained)
        entity = identifier_for("train", "rna-conflict")
        rows = {
            "train": [
                window("rna", entity, "train", first, 0),
                window("rna", entity, "train", bad_window, 2048),
            ],
            "validation": [window("rna", identifier_for("validation", "va"), "validation", "GGGG")],
            "test": [window("rna", identifier_for("test", "te"), "test", "UUUU")],
        }
        report = self.run_filter("rna", rows)
        self.assertEqual(report["summary"]["entities_kept"]["train"], 0)
        self.assertEqual(report["status"], "REVIEW")
        self.assertIn("fully-contained window conflicts with reconstructed sequence",
                      report["summary"]["entities_excluded_by_reason"])

    def test_protein_non_overlapping_windows_are_reconstructed(self) -> None:
        entity = identifier_for("train", "protein")
        rows = {
            "train": [
                window("protein", entity, "train", "MKWV", 0),
                window("protein", entity, "train", "LLAA", 4),
            ],
            "validation": [window("protein", identifier_for("validation", "va"), "validation", "GGGG")],
            "test": [window("protein", identifier_for("test", "te"), "test", "VVVV")],
        }
        report = self.run_filter("protein", rows)
        self.assertEqual(report["summary"]["entities_kept"]["train"], 1)
        self.assertEqual(report["summary"]["rows_written"], 4)

    def test_bad_window_hash_excludes_the_entire_entity(self) -> None:
        bad = window("rna", identifier_for("train", "bad"), "train", "ACGU")
        bad["sha256"] = "0" * 64
        rows = {
            "train": [bad],
            "validation": [window("rna", identifier_for("validation", "va"), "validation", "GGGG")],
            "test": [window("rna", identifier_for("test", "te"), "test", "UUUU")],
        }
        report = self.run_filter("rna", rows)
        self.assertEqual(report["summary"]["entities_kept"]["train"], 0)
        self.assertEqual(report["summary"]["rows_written"], 2)
        self.assertEqual(report["status"], "REVIEW")

    def test_same_split_duplicate_keeps_first_entity_only(self) -> None:
        sequence = "MKWVLLAA"
        rows = {
            "train": [
                window("protein", identifier_for("train", "first"), "train", sequence),
                window("protein", identifier_for("train", "second"), "train", sequence),
            ],
            "validation": [window("protein", identifier_for("validation", "va"), "validation", "GGGG")],
            "test": [window("protein", identifier_for("test", "te"), "test", "VVVV")],
        }
        report = self.run_filter("protein", rows)
        self.assertEqual(report["summary"]["entities_kept"]["train"], 1)
        self.assertEqual(report["summary"]["rows_written"], 3)


if __name__ == "__main__":
    unittest.main()
