import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import prepare_rna


class TestPrepareRNA(unittest.TestCase):
    def test_keeps_short_transcripts_and_final_chunks(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            fasta = root / "transcripts.fasta"
            fasta.write_text(
                ">NM_SHORT.1 gene_id=GENE1\n"
                + ("ACGT" * 50)
                + "\n"
                + ">NM_LONG.1 gene_id=GENE2\n"
                + ("ACGT" * 1250)
                + "\n",
                encoding="ascii",
            )
            output_dir = root / "processed"
            with patch(
                "sys.argv",
                [
                    "prepare_rna.py",
                    "--input",
                    str(fasta),
                    "--output-dir",
                    str(output_dir),
                    "--chunk-size",
                    "4096",
                    "--stride",
                    "2048",
                ],
            ):
                prepare_rna.main()

            rows = []
            for split in ("train", "validation", "test"):
                path = output_dir / f"{split}.jsonl"
                rows.extend(
                    json.loads(line)
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line
                )

            short_rows = [row for row in rows if row["transcript_id"] == "NM_SHORT.1"]
            long_rows = [row for row in rows if row["transcript_id"] == "NM_LONG.1"]
            self.assertEqual(len(short_rows), 1)
            self.assertEqual(short_rows[0]["length"], 200)
            self.assertEqual(
                [row["length"] for row in long_rows],
                [4096, 2952, 904],
            )
            self.assertTrue(all(set(row["sequence"]) <= set("ACGUN") for row in rows))


if __name__ == "__main__":
    unittest.main(verbosity=2)
