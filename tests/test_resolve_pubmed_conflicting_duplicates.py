from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from scripts.resolve_pubmed_conflicting_duplicates import resolve_file


def fingerprint(record: dict) -> str:
    payload = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResolvePubMedConflictsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "source.jsonl"
        self.output = self.root / "resolved.jsonl"
        self.quarantine = self.root / "quarantine.jsonl"
        self.report = self.root / "report.json"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def write_source(self, rows: list[dict]) -> None:
        self.source.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    def run_resolver(self, manifest: Path | None = None) -> dict:
        return resolve_file(
            self.source, self.output, self.quarantine, self.report,
            manifest_path=manifest,
        )

    def read_jsonl(self, path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_unique_and_identical_duplicates_keep_one_copy(self) -> None:
        unique = {"pmid": "100", "title": "Unique", "abstract": "A"}
        duplicate = {"pmid": "101", "title": "Same", "abstract": "B"}
        self.write_source([unique, duplicate, duplicate])

        report = self.run_resolver()

        self.assertEqual(report["status"], "PASS")
        self.assertEqual(self.read_jsonl(self.output), [unique, duplicate])
        quarantine = self.read_jsonl(self.quarantine)
        self.assertEqual(len(quarantine), 1)
        self.assertEqual(quarantine[0]["reason"], "duplicate_identical_record")
        self.assertEqual(report["summary"]["identical_duplicate_rows"], 1)

    def test_conflicting_pmid_is_fully_quarantined_without_manifest(self) -> None:
        first = {"pmid": "200", "title": "Version A", "abstract": "A"}
        second = {"pmid": "200", "title": "Version B", "abstract": "B"}
        self.write_source([{"pmid": "199", "title": "Safe", "abstract": "X"}, first, second])

        report = self.run_resolver()

        self.assertEqual(report["status"], "REVIEW")
        self.assertEqual(self.read_jsonl(self.output), [
            {"pmid": "199", "title": "Safe", "abstract": "X"}
        ])
        quarantine = self.read_jsonl(self.quarantine)
        self.assertEqual(len(quarantine), 2)
        self.assertTrue(all(x["reason"] == "unresolved_conflicting_pmid" for x in quarantine))
        self.assertEqual(report["summary"]["unresolved_conflicting_groups"], 1)

    def test_manifest_selects_exact_fingerprint_and_quarantines_other_variant(self) -> None:
        first = {"pmid": "300", "title": "Version A", "abstract": "A"}
        second = {"pmid": "300", "title": "Version B", "abstract": "B"}
        self.write_source([first, second])
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({
            "schema_version": 1,
            "resolutions": {
                "300": {
                    "selected_record_sha256": fingerprint(second),
                    "reason": "Verified against the authoritative source record.",
                }
            },
        }), encoding="utf-8")

        report = self.run_resolver(manifest)

        self.assertEqual(report["status"], "PASS")
        self.assertEqual(self.read_jsonl(self.output), [second])
        quarantine = self.read_jsonl(self.quarantine)
        self.assertEqual(len(quarantine), 1)
        self.assertEqual(quarantine[0]["record"], first)
        self.assertEqual(
            report["conflicts"][0]["resolution"]["selected_record_sha256"],
            fingerprint(second),
        )

    def test_manifest_fingerprint_must_exist_in_conflict_group(self) -> None:
        first = {"pmid": "400", "title": "A", "abstract": "A"}
        second = {"pmid": "400", "title": "B", "abstract": "B"}
        self.write_source([first, second])
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps({
            "schema_version": 1,
            "resolutions": {
                "400": {"selected_record_sha256": "0" * 64, "reason": "Reviewed."}
            },
        }), encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "not present"):
            self.run_resolver(manifest)

    def test_existing_outputs_are_not_overwritten_by_default(self) -> None:
        self.write_source([{"pmid": "500", "title": "A", "abstract": "A"}])
        self.output.write_text("keep me\n", encoding="utf-8")

        with self.assertRaises(FileExistsError):
            self.run_resolver()

        self.assertEqual(self.output.read_text(encoding="utf-8"), "keep me\n")

    def test_blank_line_and_missing_pmid_are_rejected(self) -> None:
        self.source.write_text('{"pmid":"600","title":"A","abstract":"A"}\n\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "blank lines"):
            self.run_resolver()

        self.write_source([{"title": "No PMID", "abstract": "A"}])
        with self.assertRaisesRegex(ValueError, "missing or empty PMID"):
            self.run_resolver()


if __name__ == "__main__":
    unittest.main()
