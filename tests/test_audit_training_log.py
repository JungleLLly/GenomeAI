import json
import tempfile
import unittest
from pathlib import Path

from scripts.audit_training_log import audit_training_log


class TrainingLogAuditTests(unittest.TestCase):
    def _audit(self, rows):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "training_log.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return audit_training_log(path)

    def test_recognizes_corrected_train_loss_metadata(self):
        report = self._audit([
            {
                "timestamp_utc": "2027-01-02T00:00:00+00:00",
                "modality": "text",
                "event": "train",
                "step": 20,
                "metrics": {"loss": 4.2, "gradient_norm": 0.8, "learning_rate": 0.0002},
                "metadata": {
                    "micro_batches": 160,
                    "optimizer_steps": 20,
                    "loss_aggregation": "arithmetic_mean_of_micro_batch_losses",
                },
            },
            {
                "timestamp_utc": "2027-01-02T00:01:00+00:00",
                "modality": "text",
                "event": "validation",
                "step": 20,
                "metrics": {"loss": 4.1, "perplexity": 60.3},
                "metadata": {},
            },
        ])
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["train_loss_status"], "verified_micro_batch_mean")
        self.assertEqual(report["event_counts"]["train"], 1)
        self.assertEqual(report["metrics"]["train"]["gradient_norm"]["last"], 0.8)

    def test_marks_unversioned_historical_train_loss_unverified(self):
        report = self._audit([{
            "timestamp_utc": "2027-01-02T00:00:00+00:00",
            "modality": "text",
            "event": "train",
            "step": 20,
            "metrics": {"loss": 85.0, "learning_rate": 0.0002},
            "metadata": {},
        }])
        self.assertEqual(report["status"], "WARN")
        self.assertEqual(report["train_loss_status"], "unverified_legacy_or_mixed")
        self.assertIn("train_loss_not_comparable", {item["code"] for item in report["warnings"]})

    def test_reports_step_regression(self):
        report = self._audit([
            {"modality": "text", "event": "train", "step": 40, "metrics": {}, "metadata": {}},
            {"modality": "text", "event": "validation", "step": 20, "metrics": {}, "metadata": {}},
        ])
        self.assertEqual(report["status"], "FAIL")
        self.assertIn("step_regression", {item["code"] for item in report["issues"]})

    def test_reports_invalid_metric_values(self):
        report = self._audit([{
            "modality": "text",
            "event": "validation",
            "step": 20,
            "metrics": {"loss": float("nan"), "perplexity": -1},
            "metadata": {},
        }])
        codes = {item["code"] for item in report["issues"]}
        self.assertIn("invalid_validation_loss", codes)
        self.assertIn("invalid_validation_perplexity", codes)

    def test_empty_log_is_failure(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        path = Path(temporary.name) / "empty.jsonl"
        path.write_text("", encoding="utf-8")
        report = audit_training_log(path)
        self.assertEqual(report["status"], "FAIL")
        self.assertIn("no_valid_records", {item["code"] for item in report["issues"]})


if __name__ == "__main__":
    unittest.main()
