import json
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

from scripts import prepare_protein


class TestPrepareProtein(unittest.TestCase):
    def test_splits_by_protein_and_keeps_tail_chunks(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            fasta = root / "proteins.fasta"
            fasta.write_text(
                ">NP_SHORT.1 [gene=SHORT] [protein=short protein]\n"
                "ACDEFGHIK\n"
                ">NP_LONG.1 [gene=LONG] [protein=long protein]\n"
                + ("ACDEFGHIKLMNPQRSTVWY" * 60)
                + "\n",
                encoding="ascii",
            )
            output_dir = root / "processed"
            with patch(
                "sys.argv",
                [
                    "prepare_protein.py",
                    "--input",
                    str(fasta),
                    "--output-dir",
                    str(output_dir),
                    "--chunk-size",
                    "512",
                ],
            ):
                prepare_protein.main()

            split_proteins = defaultdict(set)
            all_records = []
            for split in ("train", "validation", "test"):
                path = output_dir / f"{split}.jsonl"
                for line in path.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    self.assertEqual(row["split"], split)
                    self.assertTrue(set(row["sequence"]) <= set(prepare_protein.AMINO_ACIDS))
                    split_proteins[row["protein_id"]].add(split)
                    all_records.append(row)
            self.assertTrue(all(len(splits) == 1 for splits in split_proteins.values()))
            long_rows = [row for row in all_records if row["protein_id"] == "NP_LONG.1"]
            self.assertEqual([row["length"] for row in long_rows], [512, 512, 176])
            short_rows = [row for row in all_records if row["protein_id"] == "NP_SHORT.1"]
            self.assertEqual(len(short_rows), 1)
            self.assertEqual(short_rows[0]["gene_name"], "SHORT")


if __name__ == "__main__":
    unittest.main(verbosity=2)
