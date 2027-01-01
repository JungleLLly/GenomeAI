from __future__ import annotations

import unittest

from scripts.train_biotextgpt import mean_metric


class TrainingMetricAggregationTests(unittest.TestCase):
    def test_averages_micro_batch_losses_by_actual_count(self):
        self.assertAlmostEqual(mean_metric(16.0, 8, "training loss"), 2.0)

    def test_averages_gradient_norms_by_optimizer_step_count(self):
        self.assertAlmostEqual(mean_metric(6.0, 3, "gradient norm"), 2.0)

    def test_rejects_empty_metric_window(self):
        with self.assertRaisesRegex(ValueError, "count must be positive"):
            mean_metric(0.0, 0, "training loss")


if __name__ == "__main__":
    unittest.main()
