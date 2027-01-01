from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from genome_data.conversion import convert_multimodal_records, stable_split
from genome_data.schema import BioTextRecord, SequenceRecord


class MultimodalRecordConversionTests(unittest.TestCase):
    def _write(self, path: Path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def test_converts_legacy_sequence_rows_to_canonical_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dna = self._write(root / "dna.jsonl", [{
                "chromosome": "chr22", "start": 0, "end": 4,
                "sequence": "ACGT", "split": "train",
                "valid_fraction": 1.0, "gc_fraction": 0.5, "n_fraction": 0.0,
            }])
            report = convert_multimodal_records(dna_inputs=[dna], output_dir=root / "out")
            row = json.loads(Path(report["outputs"]["dna"]).read_text(encoding="utf-8"))
            record = SequenceRecord.from_dict(row)
            self.assertEqual(record.modality.value, "dna")
            self.assertEqual(record.entity.entity_id, "chr22")
            self.assertEqual(record.coordinates.start, 0)
            self.assertEqual(record.sequence_metadata.length, 4)
            self.assertEqual(record.split, "train")
            self.assertEqual(report["audit"]["modalities"]["dna"]["records"], 1)

    def test_converts_pubmed_jsonl_and_assigns_deterministic_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self._write(root / "pubmed.jsonl", [{
                "pmid": "12345", "title": "A genome study",
                "abstract": [{"label": "BACKGROUND", "text": "A useful abstract."}],
                "doi": "10.1000/example",
            }])
            report = convert_multimodal_records(
                text_inputs=[source], output_dir=root / "out", seed=17
            )
            row = json.loads(Path(report["outputs"]["text"]).read_text(encoding="utf-8"))
            record = BioTextRecord.from_dict(row)
            self.assertEqual(record.record_id, "pubmed:12345")
            self.assertEqual(record.source_accession, "12345")
            self.assertEqual(record.split, stable_split("12345", 17))
            self.assertIn("BACKGROUND: A useful abstract.", record.text)

    def test_duplicate_identical_records_are_deduplicated(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            row = {"transcript_id": "NM_1.1", "gene_id": "G1",
                   "sequence": "ACGU", "split": "train"}
            source = self._write(root / "rna.jsonl", [row, row])
            report = convert_multimodal_records(rna_inputs=[source], output_dir=root / "out")
            self.assertEqual(report["source_stats"]["rna"]["records"], 1)
            self.assertEqual(report["source_stats"]["rna"]["duplicate_identical_record_ids"], 1)

    def test_conflicting_duplicate_record_ids_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"protein_id": "NP_1.1", "sequence": "MPEP", "split": "train"},
                {"protein_id": "NP_1.1", "sequence": "MPEQ", "split": "train"},
            ]
            source = self._write(root / "protein.jsonl", rows)
            with self.assertRaisesRegex(ValueError, "Conflicting duplicate record_id"):
                convert_multimodal_records(protein_inputs=[source], output_dir=root / "out")

    def test_reports_cross_split_rna_parent_entity_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"transcript_id": "NM_1.1", "gene_id": "G1",
                 "sequence": "ACGU", "split": "train", "start": 0, "end": 4},
                {"transcript_id": "NM_1.1", "gene_id": "G1",
                 "sequence": "UGCA", "split": "test", "start": 4, "end": 8},
            ]
            source = self._write(root / "rna.jsonl", rows)
            report = convert_multimodal_records(rna_inputs=[source], output_dir=root / "out")
            self.assertEqual(report["audit"]["cross_split_parent_entity_count"], 1)

    def test_reports_cross_split_dna_coordinate_overlap(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"chromosome": "chr1", "start": 0, "end": 6,
                 "sequence": "ACGTAC", "split": "train"},
                {"chromosome": "chr1", "start": 4, "end": 10,
                 "sequence": "ACGTAC", "split": "test"},
            ]
            source = self._write(root / "dna.jsonl", rows)
            report = convert_multimodal_records(dna_inputs=[source], output_dir=root / "out")
            self.assertEqual(report["audit"]["cross_split_dna_coordinate_overlap_count"], 1)

    def test_source_files_are_not_modified(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self._write(root / "dna.jsonl", [{
                "chromosome": "chr22", "start": 0, "end": 4,
                "sequence": "ACGT", "split": "train",
            }])
            before = source.read_bytes()
            convert_multimodal_records(dna_inputs=[source], output_dir=root / "out")
            self.assertEqual(source.read_bytes(), before)

    def test_requires_at_least_one_input(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, "At least one modality"):
                convert_multimodal_records(output_dir=Path(temp) / "out")


if __name__ == "__main__":
    unittest.main()
