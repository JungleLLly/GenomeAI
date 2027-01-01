from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_pubmed_duplicates import audit_and_deduplicate


class PubMedDuplicateAuditTests(unittest.TestCase):
    def _write(self, path: Path, rows):
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        return path

    def test_identical_duplicates_are_deduplicated_and_counted(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            row = {"pmid": "1", "title": "Title", "abstract": "Abstract"}
            source = self._write(root / "source.jsonl", [row, row])
            report = audit_and_deduplicate(
                source, root / "clean.jsonl", root / "quarantine.jsonl", root / "audit.json"
            )
            output = [json.loads(line) for line in (root / "clean.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(output, [row])
            self.assertEqual(report["identical_duplicate_records_removed"], 1)
            self.assertEqual(report["quarantined_records"], 0)

    def test_all_records_in_conflicting_pmid_group_are_quarantined(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"pmid": "2", "title": "Title", "abstract": "Preferred-looking version"},
                {"pmid": "2", "title": "Title", "abstract": "Different version"},
                {"pmid": "3", "title": "Other", "abstract": "Valid"},
            ]
            source = self._write(root / "source.jsonl", rows)
            report = audit_and_deduplicate(
                source, root / "clean.jsonl", root / "quarantine.jsonl", root / "audit.json"
            )
            clean = [json.loads(line) for line in (root / "clean.jsonl").read_text(encoding="utf-8").splitlines()]
            quarantine = [json.loads(line) for line in (root / "quarantine.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["pmid"] for row in clean], ["3"])
            self.assertEqual([row["source_line"] for row in quarantine], [1, 2])
            self.assertEqual(report["conflicting_pmid_groups"], 1)
            self.assertEqual(report["quarantined_records"], 2)

    def test_missing_pmid_records_are_retained_independently(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"title": "No PMID A", "abstract": "A"},
                {"title": "No PMID A", "abstract": "A"},
            ]
            source = self._write(root / "source.jsonl", rows)
            report = audit_and_deduplicate(
                source, root / "clean.jsonl", root / "quarantine.jsonl", root / "audit.json"
            )
            self.assertEqual(report["records_without_pmid_retained"], 2)
            self.assertEqual(report["retained_records"], 2)

    def test_source_is_not_modified_and_quarantine_has_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"pmid": "4", "title": "Title", "abstract": "A"},
                {"pmid": "4", "title": "Title", "abstract": "B"},
            ]
            source = self._write(root / "source.jsonl", rows)
            before = source.read_bytes()
            audit_and_deduplicate(
                source, root / "clean.jsonl", root / "quarantine.jsonl", root / "audit.json"
            )
            self.assertEqual(source.read_bytes(), before)
            quarantine_row = json.loads((root / "quarantine.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(len(quarantine_row["record_sha256"]), 64)
            audit = json.loads((root / "audit.json").read_text(encoding="utf-8"))
            self.assertFalse(audit["policy"]["source_mutated"])

    def test_existing_outputs_fail_without_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self._write(root / "source.jsonl", [
                {"pmid": "5", "title": "Title", "abstract": "A"}
            ])
            output = root / "clean.jsonl"
            output.write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                audit_and_deduplicate(
                    source, output, root / "quarantine.jsonl", root / "audit.json"
                )


if __name__ == "__main__":
    unittest.main()
