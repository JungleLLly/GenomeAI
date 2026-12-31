import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.download_ncbi_proteins import (
    download_proteins,
    read_accessions,
)


class TestNCBIProteinDownloader(unittest.TestCase):
    def test_read_accessions_deduplicates_and_ignores_comments(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "accessions.txt"
            path.write_text(
                "# list\nNP_000537.3\nNP_000537.3\nXP_123.1\n",
                encoding="utf-8",
            )
            self.assertEqual(
                read_accessions(["NP_000537.3"], path),
                ["NP_000537.3", "XP_123.1"],
            )

    def test_download_writes_fasta_and_manifest(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output = root / "proteins.fasta"
            manifest_path = root / "manifest.json"
            fasta = ">NP_000537.3 example\nMPEPTIDE\n"
            with patch(
                "scripts.download_ncbi_proteins.fetch_fasta",
                return_value=fasta,
            ) as fetch:
                manifest = download_proteins(
                    ["NP_000537.3"],
                    output,
                    manifest_path,
                    delay_seconds=0,
                )
            fetch.assert_called_once()
            self.assertEqual(output.read_text(encoding="ascii"), fasta)
            self.assertEqual(manifest["record_count"], 1)
            self.assertEqual(
                json.loads(manifest_path.read_text(encoding="utf-8")),
                manifest,
            )
            self.assertFalse(output.with_name(output.name + ".part").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
