from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_multimodal_pretraining_readiness import audit_readiness


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def sequence_record(record_id: str, modality: str, sequence: str, split: str) -> dict:
    return {
        "record_id": record_id,
        "modality": modality,
        "entity": {"entity_type": "gene", "entity_id": "gene:1"},
        "sequence": sequence,
        "sequence_metadata": {"length": len(sequence)},
        "split": split,
    }


def alignment_row(
    example_id: str,
    split: str,
    source_id: str,
    target_id: str,
    source_modality: str = "dna",
    target_modality: str = "protein",
) -> dict:
    return {
        "example_id": example_id,
        "split": split,
        "pair": {
            "source_record_id": source_id,
            "source_modality": source_modality,
            "source_entity_id": "entity:source",
            "target_record_id": target_id,
            "target_modality": target_modality,
            "target_entity_id": "entity:target",
            "relation_id": "rel:1",
            "relation_type": "encodes",
            "evidence": [{"source": "test", "source_id": "evidence:1"}],
        },
    }


class MultimodalPretrainingReadinessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.alignment = self.root / "alignment.jsonl"
        self.paths = {
            modality: self.root / f"{modality}.jsonl"
            for modality in ("dna", "rna", "protein", "text")
        }

    def tearDown(self) -> None:
        self.temp.cleanup()

    def audit(self) -> dict:
        return audit_readiness(self.alignment, self.paths)

    def test_complete_referenced_records_pass_data_contract(self) -> None:
        write_jsonl(
            self.alignment,
            [
                alignment_row("train-1", "train", "dna-1", "protein-1"),
                alignment_row(
                    "val-1", "validation", "rna-1", "text-1", "rna", "text"
                ),
            ],
        )
        write_jsonl(
            self.paths["dna"],
            [
                sequence_record("dna-1", "dna", "ACGTACGT", "train"),
            ],
        )
        write_jsonl(
            self.paths["protein"],
            [sequence_record("protein-1", "protein", "MKWV", "train")],
        )
        write_jsonl(
            self.paths["rna"],
            [sequence_record("rna-1", "rna", "ACGU", "validation")],
        )
        write_jsonl(
            self.paths["text"],
            [{"record_id": "text-1", "text": "gene expression context", "split": "validation"}],
        )

        report = self.audit()
        self.assertEqual(
            report["status"], "data_contract_passed_model_checks_pending"
        )
        self.assertEqual(report["alignment"]["splits"]["train"], 1)
        self.assertEqual(report["alignment"]["splits"]["validation"], 1)
        self.assertEqual(report["blockers"], [])
        self.assertEqual(report["alignment"]["missing_modalities"], [])
        self.assertEqual(
            set(report["alignment"]["modality_coverage"]),
            {"dna", "rna", "protein", "text"},
        )

    def test_missing_rna_or_text_alignment_coverage_blocks_readiness(self) -> None:
        for missing_modality, target in (("rna", "text"), ("text", "rna")):
            with self.subTest(missing_modality=missing_modality):
                write_jsonl(
                    self.alignment,
                    [
                        alignment_row("train-1", "train", "dna-1", "protein-1"),
                        alignment_row(
                            "val-1", "validation", "protein-2", f"{target}-1",
                            "protein", target,
                        ),
                    ],
                )
                for modality in ("dna", "rna", "protein", "text"):
                    write_jsonl(self.paths[modality], [])
                report = self.audit()
                self.assertEqual(report["status"], "blocked")
                self.assertIn("missing_modality_coverage", report["blockers"])
                self.assertIn(missing_modality, report["alignment"]["missing_modalities"])

    def test_missing_referenced_record_blocks_readiness(self) -> None:
        write_jsonl(
            self.alignment,
            [
                alignment_row("train-1", "train", "missing-dna", "protein-1"),
                alignment_row("val-1", "validation", "missing-dna-val", "protein-2"),
            ],
        )
        write_jsonl(self.paths["dna"], [])
        write_jsonl(
            self.paths["protein"],
            [
                sequence_record("protein-1", "protein", "MKWV", "train"),
                sequence_record("protein-2", "protein", "ACDE", "validation"),
            ],
        )
        write_jsonl(self.paths["rna"], [])
        write_jsonl(self.paths["text"], [])

        report = self.audit()
        self.assertEqual(report["status"], "blocked")
        self.assertIn("dna_referenced_records_missing", report["blockers"])

    def test_legacy_preparer_rows_are_not_mistaken_for_unified_records(self) -> None:
        write_jsonl(
            self.alignment,
            [
                alignment_row("train-1", "train", "dna-1", "protein-1"),
                alignment_row("val-1", "validation", "dna-2", "protein-2"),
            ],
        )
        write_jsonl(
            self.paths["dna"],
            [
                {"chromosome": "chr1", "sequence": "ACGT", "split": "train"},
                {"chromosome": "chr1", "sequence": "TGCA", "split": "validation"},
            ],
        )
        write_jsonl(
            self.paths["protein"],
            [
                sequence_record("protein-1", "protein", "MKWV", "train"),
                sequence_record("protein-2", "protein", "ACDE", "validation"),
            ],
        )
        write_jsonl(self.paths["rna"], [])
        write_jsonl(self.paths["text"], [])

        report = self.audit()
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(
            report["records"]["dna"]["legacy_rows_without_record_id"], 2
        )
        self.assertIn("dna_referenced_records_missing", report["blockers"])

    def test_invalid_alphabet_and_cross_split_reuse_are_reported(self) -> None:
        write_jsonl(
            self.alignment,
            [
                alignment_row("train-1", "train", "dna-1", "protein-1"),
                alignment_row("val-1", "validation", "dna-1", "protein-2"),
            ],
        )
        write_jsonl(
            self.paths["dna"],
            [sequence_record("dna-1", "dna", "ACGTZ", "train")],
        )
        write_jsonl(
            self.paths["protein"],
            [
                sequence_record("protein-1", "protein", "MKWV", "train"),
                sequence_record("protein-2", "protein", "ACDE", "validation"),
            ],
        )
        write_jsonl(self.paths["rna"], [])
        write_jsonl(self.paths["text"], [])

        report = self.audit()
        self.assertEqual(report["status"], "blocked")
        self.assertIn("alignment_metadata_invalid", report["blockers"])
        self.assertTrue(
            any("cross_split_record:dna:dna-1" in item for item in report["issues"])
        )
        self.assertIn("dna_invalid_records", report["blockers"])

    def test_missing_train_or_validation_split_blocks_readiness(self) -> None:
        write_jsonl(
            self.alignment,
            [alignment_row("train-1", "train", "dna-1", "protein-1")],
        )
        write_jsonl(
            self.paths["dna"],
            [sequence_record("dna-1", "dna", "ACGTAC", "train")],
        )
        write_jsonl(
            self.paths["protein"],
            [sequence_record("protein-1", "protein", "MKWV", "train")],
        )
        write_jsonl(self.paths["rna"], [])
        write_jsonl(self.paths["text"], [])

        report = self.audit()
        self.assertIn("validation_split_empty", report["blockers"])


if __name__ == "__main__":
    unittest.main()
