import json
import tempfile
import unittest
from pathlib import Path

from scripts.recover_sequence_splits import recover
from scripts import prepare_protein, prepare_rna


class TestRecoverSequenceSplits(unittest.TestCase):
    def _fasta(self, root: Path, modality: str) -> Path:
        helper = prepare_rna if modality == "rna" else prepare_protein
        ids = {}
        for i in range(1000):
            identifier = f"RECOVERY_{i}"
            ids.setdefault(helper.stable_split(identifier, 42), identifier)
            if len(ids) == 3:
                break
        self.assertEqual(set(ids), {"train", "validation", "test"})
        if modality == "rna":
            rows = [f">{ids['train']}\nACGTACGT\n",
                    f">{ids['validation']}\nTTTTCCCC\n",
                    f">{ids['test']}\nGGGGAAAA\n"]
        else:
            rows = [f">{ids['train']}\nACDEFGHIK\n",
                    f">{ids['validation']}\nLMNPQRSTV\n",
                    f">{ids['test']}\nWYACDEFGH\n"]
        path = root / f"{modality}.fasta"
        path.write_text("".join(rows), encoding="ascii")
        return path

    def test_rna_only_validation_test_and_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = recover(
                modality="rna", input_path=self._fasta(root, "rna"),
                output_dir=root / "out", chunk_size=4, stride=4, seed=42,
            )
            self.assertEqual(result["window_counts"], {"validation": 2, "test": 2})
            self.assertFalse((root / "out/train.jsonl").exists())
            self.assertTrue((root / "out/recovery_audit.json").is_file())
            for split in ("validation", "test"):
                rows = [json.loads(line) for line in (root / "out" / f"{split}.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 2)
                self.assertTrue(all(row["split"] == split for row in rows))
                self.assertTrue(all(set(row["sequence"]) <= set("ACGUN") for row in rows))

    def test_protein_only_validation_test(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = recover(
                modality="protein", input_path=self._fasta(root, "protein"),
                output_dir=root / "out", chunk_size=4, stride=4, seed=42,
            )
            self.assertEqual(result["window_counts"], {"validation": 3, "test": 3})
            self.assertFalse((root / "out/train.jsonl").exists())
            for split in ("validation", "test"):
                rows = [json.loads(line) for line in (root / "out" / f"{split}.jsonl").read_text().splitlines()]
                self.assertTrue(rows)
                self.assertTrue(all(row["split"] == split for row in rows))
                self.assertTrue(all(set(row["sequence"]) <= set(prepare_protein.AMINO_ACIDS) for row in rows))

    def test_dry_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = recover(
                modality="rna", input_path=self._fasta(root, "rna"),
                output_dir=root / "dry", chunk_size=4, stride=4,
                seed=42, dry_run=True,
            )
            self.assertTrue(result["dry_run"])
            self.assertFalse((root / "dry/validation.jsonl").exists())
            self.assertFalse((root / "dry/test.jsonl").exists())

    def test_refuses_overwrite_and_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = self._fasta(root, "rna")
            out = root / "existing"
            out.mkdir()
            target = out / "validation.jsonl"
            target.write_text("keep this\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                recover(modality="rna", input_path=source, output_dir=out,
                        chunk_size=4, stride=4, seed=42)
            self.assertEqual(target.read_text(encoding="utf-8"), "keep this\n")

    def test_expected_source_md5_is_checked(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaisesRegex(ValueError, "MD5 mismatch"):
                recover(modality="rna", input_path=self._fasta(root, "rna"),
                        output_dir=root / "out", chunk_size=4, stride=4,
                        seed=42, expected_md5="0" * 32, dry_run=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
