from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_pubmed_duplicates import audit_and_deduplicate


class PubMedDuplicateAuditTests(unittest.TestCase):
    def _write(self, path: Path, rows):
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        return path

    def _run(self, root: Path, rows):
        source = self._write(root / "source.jsonl", rows)
        return audit_and_deduplicate(source, root / "clean.jsonl", root / "quarantine.jsonl", root / "audit.json", metadata_path=root / "metadata.jsonl")

    def test_identical_full_records_are_deduplicated(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            row = {"pmid": "1", "title": "Title", "abstract": "Abstract", "doi": "10.1/a"}
            report = self._run(root, [row, row])
            output = [json.loads(line) for line in (root / "clean.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(output, [row])
            self.assertEqual(report["exact_duplicate_records_removed"], 1)
            self.assertEqual(report["metadata_only_duplicate_groups"], 0)

    def test_metadata_only_variants_are_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            first = {"pmid": "2", "title": "Title", "abstract": "Same", "journal": "A", "doi": "10.1/a"}
            second = {"pmid": "2", "title": "Title", "abstract": "Same", "journal": "B", "doi": "10.1/a"}
            report = self._run(root, [first, second])
            clean = [json.loads(line) for line in (root / "clean.jsonl").read_text(encoding="utf-8").splitlines()]
            metadata = [json.loads(line) for line in (root / "metadata.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(clean, [first])
            self.assertEqual(len(metadata), 2)
            self.assertTrue(metadata[0]["is_retained_candidate"])
            self.assertFalse(metadata[1]["is_retained_candidate"])
            self.assertEqual(report["metadata_only_duplicate_groups"], 1)
            self.assertEqual(report["metadata_variant_records_preserved"], 2)

    def test_content_conflict_quarantines_every_record(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [{"pmid": "3", "title": "Title", "abstract": "A"}, {"pmid": "3", "title": "Title", "abstract": "B"}, {"pmid": "4", "title": "Other", "abstract": "Valid"}]
            report = self._run(root, rows)
            clean = [json.loads(line) for line in (root / "clean.jsonl").read_text(encoding="utf-8").splitlines()]
            quarantine = [json.loads(line) for line in (root / "quarantine.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["pmid"] for row in clean], ["4"])
            self.assertEqual([row["source_line"] for row in quarantine], [1, 2])
            self.assertEqual(report["content_conflict_groups"], 1)

    def test_multiple_dois_quarantine_even_when_text_matches(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [{"pmid": "5", "title": "Title", "abstract": "Same", "doi": "10.1/a"}, {"pmid": "5", "title": "Title", "abstract": "Same", "doi": "10.1/b"}]
            report = self._run(root, rows)
            self.assertEqual(report["doi_conflict_groups"], 1)
            self.assertEqual(report["quarantined_records"], 2)
            self.assertEqual(report["retained_records"], 0)

    def test_missing_pmid_records_are_retained_independently(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [{"title": "No PMID", "abstract": "A"}, {"title": "No PMID", "abstract": "A"}]
            report = self._run(root, rows)
            self.assertEqual(report["records_without_pmid_retained"], 2)
            self.assertEqual(report["retained_records"], 2)

    def test_source_is_unchanged_and_quarantine_has_hashes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [{"pmid": "6", "title": "Title", "abstract": "A"}, {"pmid": "6", "title": "Title", "abstract": "B"}]
            source = self._write(root / "source.jsonl", rows)
            before = source.read_bytes()
            self._run(root, rows)
            self.assertEqual(source.read_bytes(), before)
            quarantine_row = json.loads((root / "quarantine.jsonl").read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(len(quarantine_row["record_sha256"]), 64)

    def test_existing_outputs_fail_without_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self._write(root / "source.jsonl", [{"pmid": "7", "title": "Title", "abstract": "A"}])
            output = root / "clean.jsonl"
            output.write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                audit_and_deduplicate(source, output, root / "quarantine.jsonl", root / "audit.json", metadata_path=root / "metadata.jsonl")


if __name__ == "__main__":
    unittest.main()
