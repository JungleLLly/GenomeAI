from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_pubmed_conflict_unicode import audit_conflicts


class PubMedConflictUnicodeAuditTests(unittest.TestCase):
    def _fixture(self, root: Path, rows):
        source = root / "source.jsonl"
        source.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )
        conflicts = []
        by_pmid = {}
        for line, row in enumerate(rows, 1):
            by_pmid.setdefault(str(row["pmid"]), []).append((line, row))
        for pmid, entries in by_pmid.items():
            if len(entries) < 2:
                continue
            hashes = [
                hashlib.sha256(
                    json.dumps(row, ensure_ascii=False, sort_keys=True,
                               separators=(",", ":"), allow_nan=False).encode("utf-8")
                ).hexdigest()
                for _, row in entries
            ]
            conflicts.append({
                "pmid": pmid,
                "record_count": len(entries),
                "source_lines": [line for line, _ in entries],
                "record_sha256": hashes,
            })
        audit = root / "duplicate_audit.json"
        audit.write_text(json.dumps({
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "conflicts": conflicts,
        }), encoding="utf-8")
        return source, audit

    def test_explicit_suspicious_codepoints(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"pmid": "1", "title": "Title", "abstract": "H" + chr(0x2082) + "DCFDA"},
                {"pmid": "1", "title": "Title", "abstract": "H" + chr(0x7AC4) + chr(0x201A) + "DCFDA"},
            ]
            source, audit = self._fixture(root, rows)
            report = audit_conflicts(source, audit, root / "out.json",
                                     suspicious_codepoints={0x7AC4, 0x201A})
            group = report["groups"][0]
            self.assertEqual(group["category"], "encoding_suspect")
            self.assertIn("U+7AC4", {x["codepoint"] for x in group["changed_codepoints"]})
            self.assertIn("U+201A", {x["codepoint"] for x in group["changed_codepoints"]})

    def test_unicode_normalization_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"pmid": "2", "title": "Title", "abstract": "caf" + chr(0x00E9)},
                {"pmid": "2", "title": "Title", "abstract": "cafe" + chr(0x0301)},
            ]
            source, audit = self._fixture(root, rows)
            report = audit_conflicts(source, audit, root / "out.json")
            self.assertEqual(report["groups"][0]["fields"]["abstract"]["category"],
                             "unicode_normalization_only")

    def test_whitespace_only(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"pmid": "3", "title": "Title", "abstract": "alpha beta"},
                {"pmid": "3", "title": "Title", "abstract": "alpha  beta"},
            ]
            source, audit = self._fixture(root, rows)
            report = audit_conflicts(source, audit, root / "out.json")
            self.assertEqual(report["groups"][0]["fields"]["abstract"]["category"],
                             "whitespace_only")

    def test_rejects_source_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"pmid": "4", "title": "Title", "abstract": "A"},
                {"pmid": "4", "title": "Title", "abstract": "B"},
            ]
            source, audit = self._fixture(root, rows)
            source.write_text(source.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                audit_conflicts(source, audit, root / "out.json")

    def test_rejects_record_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"pmid": "5", "title": "Title", "abstract": "A"},
                {"pmid": "5", "title": "Title", "abstract": "B"},
            ]
            source, audit = self._fixture(root, rows)
            data = json.loads(audit.read_text(encoding="utf-8"))
            data["conflicts"][0]["record_sha256"][0] = "0" * 64
            audit.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "record hash mismatch"):
                audit_conflicts(source, audit, root / "out.json")

    def test_source_remains_unchanged_and_output_uses_escaped_text(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = [
                {"pmid": "6", "title": "Title", "abstract": "H" + chr(0x7AC4) + "X"},
                {"pmid": "6", "title": "Title", "abstract": "HX"},
            ]
            source, audit = self._fixture(root, rows)
            before = source.read_bytes()
            output = root / "out.json"
            audit_conflicts(source, audit, output, suspicious_codepoints={0x7AC4})
            self.assertEqual(source.read_bytes(), before)
            self.assertIn("\\\\u7ac4", output.read_text(encoding="utf-8").lower())


if __name__ == "__main__":
    unittest.main()
