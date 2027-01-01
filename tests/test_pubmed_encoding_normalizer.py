from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.normalize_pubmed_encoding import normalize_file, normalize_record


class PubMedEncodingNormalizerTests(unittest.TestCase):
    def test_maps_cp1252_and_preserves_valid_utf8(self) -> None:
        raw = (
            b'{"pmid":"1","title":"caf\xc3\xa9 \x97 study",'
            b'"abstract":"normal"}\n'
        )
        counts = {}
        from collections import Counter

        record, events = normalize_record(raw, counts=Counter(counts))
        self.assertEqual(record["title"], "café — study")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["original_byte_hex"], "0x97")
        self.assertEqual(events[0]["action"], "mapped_cp1252")

    def test_preserves_undefined_cp1252_byte_as_c1(self) -> None:
        raw = b'{"pmid":"2","title":"x\x81y","abstract":"z"}\n'
        from collections import Counter

        counts = Counter()
        record, events = normalize_record(raw, counts=counts)
        self.assertEqual(record["title"], "x\u0081y")
        self.assertEqual(events[0]["action"], "preserved_as_c1")
        self.assertEqual(counts["undefined_bytes_preserved"], 1)

    def test_nested_values_are_normalized(self) -> None:
        raw = (
            b'{"pmid":"3","title":"title","abstract":"body",'
            b'"metadata":{"journal":"A\x97B"},"tags":["x\x85y"]}\n'
        )
        record, events = normalize_record(raw)
        self.assertEqual(record["metadata"]["journal"], "A—B")
        self.assertEqual(record["tags"], ["x…y"])
        self.assertEqual(len(events), 2)

    def test_rejects_missing_required_fields(self) -> None:
        with self.assertRaisesRegex(ValueError, "Missing required field"):
            normalize_record(b'{"pmid":"4","title":"only title"}\n')

    def test_file_writes_utf8_output_and_audit_without_mutating_source(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source.jsonl"
            output = root / "normalized.jsonl"
            audit_path = root / "audit.json"
            original = (
                b'{"pmid":"10","title":"caf\xc3\xa9 \x97 study",'
                b'"abstract":"abstract"}\n'
            )
            source.write_bytes(original)

            audit = normalize_file(source, output, audit_path)

            self.assertEqual(source.read_bytes(), original)
            normalized_bytes = output.read_bytes()
            normalized_bytes.decode("utf-8", errors="strict")
            row = json.loads(normalized_bytes.decode("utf-8"))
            self.assertEqual(row["title"], "café — study")
            self.assertEqual(audit["total_records"], 1)
            self.assertEqual(audit["repair_event_count"], 1)
            self.assertEqual(json.loads(audit_path.read_text("utf-8"))["repair_event_count"], 1)

    def test_strict_undefined_mode_does_not_commit_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source.jsonl"
            output = root / "normalized.jsonl"
            audit_path = root / "audit.json"
            source.write_bytes(b'{"pmid":"11","title":"x\x81","abstract":"y"}\n')

            with self.assertRaisesRegex(ValueError, "Strict mode rejected"):
                normalize_file(
                    source,
                    output,
                    audit_path,
                    strict_undefined=True,
                )

            self.assertFalse(output.exists())
            self.assertFalse(audit_path.exists())

    def test_rejects_malformed_json_without_committing_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source.jsonl"
            output = root / "normalized.jsonl"
            audit_path = root / "audit.json"
            source.write_bytes(b'{"pmid":"12","title":}\n')

            with self.assertRaisesRegex(ValueError, "Failed to normalize line 1"):
                normalize_file(source, output, audit_path)

            self.assertFalse(output.exists())
            self.assertFalse(audit_path.exists())


if __name__ == "__main__":
    unittest.main()
