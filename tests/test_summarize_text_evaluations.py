import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_text_evaluations import (
    REPORT_FILES,
    build_summary,
    render_markdown,
)


class TextEvaluationSummaryTests(unittest.TestCase):
    def _write_reports(self, root: Path, *, tokenizer_hash="abc", legacy=False):
        for index, dataset in enumerate(("train", "validation", "test")):
            report = {
                "checkpoint": "checkpoints/best.pt",
                "checkpoint_global_step": 5000,
                "checkpoint_best_metric": 4.7,
                "modality": "text",
                "tokenizer_sha256": tokenizer_hash,
                "device": "cuda",
                "precision": "bfloat16 autocast",
                "block_size": 512,
                "window_policy": "non_overlapping; each next-token target scored exactly once",
                "scored_next_token_targets": 99,
                "evaluation_blocks": 1,
                "mean_cross_entropy_loss": 4.4 + index * 0.1,
                "perplexity": 81.45 + index,
            }
            if legacy:
                report["test_corpus"] = f"data\\\\processed\\\\{dataset}.txt"
                report["tokenized_test_tokens"] = 100
                report["evaluation"] = "text_test_set"
            else:
                report["dataset"] = dataset
                report["corpus"] = f"data/{dataset}.txt"
                report["tokenized_corpus_tokens"] = 100
                report["evaluation"] = f"text_{dataset}_set"
            (root / REPORT_FILES[dataset]).write_text(
                json.dumps(report), encoding="utf-8"
            )

    def test_builds_summary_from_three_compatible_reports(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self._write_reports(root)
            summary = build_summary(root)

        self.assertEqual(summary["checkpoint_global_step"], 5000)
        self.assertEqual(
            list(summary["datasets"]),
            ["train", "validation", "test"],
        )
        self.assertAlmostEqual(
            summary["generalization_gaps"]["validation_minus_train_loss"],
            0.1,
        )

    def test_rejects_mismatched_tokenizer_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self._write_reports(root)
            path = root / REPORT_FILES["test"]
            report = json.loads(path.read_text(encoding="utf-8"))
            report["tokenizer_sha256"] = "different"
            path.write_text(json.dumps(report), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "tokenizer_sha256"):
                build_summary(root)

    def test_rejects_incomplete_target_scoring(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self._write_reports(root)
            path = root / REPORT_FILES["validation"]
            report = json.loads(path.read_text(encoding="utf-8"))
            report["scored_next_token_targets"] = 98
            path.write_text(json.dumps(report), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "every next-token target exactly once"):
                build_summary(root)

    def test_reads_legacy_v1_report_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self._write_reports(root, legacy=True)
            summary = build_summary(root)

        self.assertEqual(summary["datasets"]["train"]["tokenized_corpus_tokens"], 100)

    def test_markdown_contains_all_splits_and_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self._write_reports(root)
            markdown = render_markdown(build_summary(root))

        self.assertIn("| Train |", markdown)
        self.assertIn("| Validation |", markdown)
        self.assertIn("| Test |", markdown)
        self.assertIn("Generalization gaps", markdown)


if __name__ == "__main__":
    unittest.main()
