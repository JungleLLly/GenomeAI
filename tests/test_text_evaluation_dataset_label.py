import unittest
from pathlib import Path

from scripts.evaluate_text_checkpoint import resolve_dataset_name


class DatasetLabelTests(unittest.TestCase):
    def test_infers_standard_split_names(self):
        self.assertEqual(resolve_dataset_name("auto", Path("train.txt")), "train")
        self.assertEqual(resolve_dataset_name("auto", Path("validation.txt")), "validation")
        self.assertEqual(resolve_dataset_name("auto", Path("test.txt")), "test")

    def test_infers_common_aliases(self):
        self.assertEqual(resolve_dataset_name("auto", Path("training.txt")), "train")
        self.assertEqual(resolve_dataset_name("auto", Path("valid.txt")), "validation")
        self.assertEqual(resolve_dataset_name("auto", Path("val.txt")), "validation")
        self.assertEqual(resolve_dataset_name("auto", Path("testing.txt")), "test")

    def test_unknown_filename_is_custom(self):
        self.assertEqual(resolve_dataset_name("auto", Path("heldout_biology.txt")), "custom")

    def test_explicit_dataset_overrides_filename(self):
        self.assertEqual(resolve_dataset_name("validation", Path("train.txt")), "validation")


if __name__ == "__main__":
    unittest.main()
