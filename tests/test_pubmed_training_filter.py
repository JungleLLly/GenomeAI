from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.prepare_pubmed_training_data import prepare_training_data


def _canonical(row):
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


class PubMedTrainingFilterTests(unittest.TestCase):
    def _run(self, root: Path, rows, conflicts=None):
        source = root / "source.jsonl"
        source.write_text("".join(_canonical(row) + "\n" for row in rows), encoding="utf-8")
        conflict_groups = []
        for pmid, line_numbers in (conflicts or {}).items():
            conflict_groups.append({
                "pmid": pmid,
                "source_lines": line_numbers,
                "record_sha256": [
                    hashlib.sha256(_canonical(rows[index - 1]).encode("utf-8")).hexdigest()
                    for index in line_numbers
                ],
            })
        duplicate_audit = root / "duplicate_audit.json"
        duplicate_audit.write_text(json.dumps({
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "conflicts": conflict_groups,
        }), encoding="utf-8")
        output, report_path = root / "train.jsonl", root / "filter_audit.json"
        report = prepare_training_data(source, duplicate_audit, output, report_path)
        result = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        return report, result, source, duplicate_audit

    def test_excludes_all_records_in_conflict_groups(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"pmid": "10", "title": "T", "abstract": "A"},
                {"pmid": "10", "title": "T", "abstract": "B"},
                {"pmid": "11", "title": "Valid", "abstract": "Text"},
            ]
            report, result, *_ = self._run(root, rows, {"10": [1, 2]})
            self.assertEqual([row["pmid"] for row in result], ["11"])
            self.assertEqual(report["exclusion_counts"]["content_or_doi_conflict"], 2)

    def test_keeps_first_metadata_variant_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"pmid": "20", "title": "T", "abstract": "A", "journal": "first"},
                {"pmid": "20", "title": "T", "abstract": "A", "journal": "second"},
            ]
            _, result, *_ = self._run(root, rows)
            self.assertEqual(result, [rows[0]])

    def test_excludes_missing_pmid(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [{"title": "No ID", "abstract": "A"}, {"pmid": "21", "title": "T", "abstract": "A"}]
            report, result, *_ = self._run(root, rows)
            self.assertEqual([row["pmid"] for row in result], ["21"])
            self.assertEqual(report["exclusion_counts"]["missing_pmid"], 1)

    def test_excludes_c1_and_replacement_character(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"pmid": "30", "title": "bad\x81", "abstract": "A"},
                {"pmid": "31", "title": "bad\ufffd", "abstract": "A"},
                {"pmid": "32", "title": "clean", "abstract": "A"},
            ]
            report, result, *_ = self._run(root, rows)
            self.assertEqual([row["pmid"] for row in result], ["32"])
            self.assertEqual(report["exclusion_counts"]["c1_or_replacement_character"], 2)

    def test_preserves_legitimate_unicode(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            row = {"pmid": "40", "title": "H₂O₂ and α/β", "abstract": "µM ± 5"}
            _, result, *_ = self._run(root, [row])
            self.assertEqual(result, [row])

    def test_rejects_duplicate_audit_source_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, _, source, audit = self._run(root, [{"pmid": "50", "title": "T", "abstract": "A"}])
            data = json.loads(audit.read_text(encoding="utf-8"))
            data["source_sha256"] = "0" * 64
            audit.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Source SHA-256"):
                prepare_training_data(source, audit, root / "other.jsonl", root / "other_audit.json")

    def test_rejects_conflict_record_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [{"pmid": "60", "title": "T", "abstract": "A"}]
            _, _, source, audit = self._run(root, rows)
            data = json.loads(audit.read_text(encoding="utf-8"))
            data["conflicts"] = [{"pmid": "60", "source_lines": [1], "record_sha256": ["0" * 64]}]
            audit.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "record hash mismatch"):
                prepare_training_data(source, audit, root / "other.jsonl", root / "other_audit.json")

    def test_source_is_unchanged_and_outputs_are_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            _, _, source, audit = self._run(root, [{"pmid": "70", "title": "T", "abstract": "A"}])
            before = source.read_bytes()
            with self.assertRaises(FileExistsError):
                prepare_training_data(source, audit, root / "train.jsonl", root / "filter_audit.json")
            self.assertEqual(source.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
