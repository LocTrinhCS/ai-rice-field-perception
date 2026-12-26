"""Unit tests for macro/weighted F1, domain drop, multi-seed aggregation, and H1 check."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rice_perception.data.classes import SHARED_CLASSES
from rice_perception.eval.metrics import (
    aggregate_seed_results,
    check_h1_across_seeds,
    compute_classification_metrics,
    compute_domain_drop,
)


class TestMetrics(unittest.TestCase):
    def test_perfect_predictions(self) -> None:
        y = [0, 1, 2, 3, 0, 1, 2, 3]
        m = compute_classification_metrics(y, y, class_names=SHARED_CLASSES)
        self.assertAlmostEqual(m["accuracy"], 1.0)
        self.assertAlmostEqual(m["macro_f1"], 1.0)
        self.assertAlmostEqual(m["weighted_f1"], 1.0)
        self.assertEqual(m["num_samples"], 8)

    def test_imbalanced_macro_vs_weighted_f1(self) -> None:
        # Class 0 has 6 samples (all right), class 1 has 2 samples (all wrong -> predicted as 0).
        y_true = [0, 0, 0, 0, 0, 0, 1, 1]
        y_pred = [0, 0, 0, 0, 0, 0, 0, 0]
        m = compute_classification_metrics(y_true, y_pred, class_names=["a", "b"])
        # Class 0: precision=6/8=0.75, recall=1.0 -> F1=6/7; Class 1: F1=0.0
        f1_0 = 2 * 0.75 * 1.0 / 1.75
        self.assertAlmostEqual(m["macro_f1"], f1_0 / 2.0, places=6)
        self.assertAlmostEqual(m["weighted_f1"], f1_0 * 6.0 / 8.0, places=6)
        self.assertAlmostEqual(m["accuracy"], 0.75, places=6)

    def test_domain_drop_and_h1_check(self) -> None:
        src = {"macro_f1": 0.95, "accuracy": 0.96}
        tgt = {"macro_f1": 0.65, "accuracy": 0.70}
        drop = compute_domain_drop(src, tgt)
        self.assertAlmostEqual(drop["macro_f1_drop"], 0.30, places=6)
        self.assertAlmostEqual(drop["macro_f1_relative_drop"], 0.30 / 0.95, places=6)

        h1_pass = check_h1_across_seeds({42: 0.30, 43: 0.32, 44: 0.29}, {42: 0.20, 43: 0.25, 44: 0.21})
        self.assertTrue(h1_pass["h1_supported"])

        h1_fail = check_h1_across_seeds({42: 0.30, 43: 0.20, 44: 0.29}, {42: 0.20, 43: 0.25, 44: 0.21})
        self.assertFalse(h1_fail["h1_supported"])

    def test_aggregate_seed_results(self) -> None:
        agg = aggregate_seed_results([{"macro_f1": 0.6}, {"macro_f1": 0.7}, {"macro_f1": 0.8}])
        self.assertAlmostEqual(agg["macro_f1"]["mean"], 0.7, places=6)
        self.assertAlmostEqual(agg["macro_f1"]["std"], 0.1, places=6)
        self.assertEqual(agg["macro_f1"]["n"], 3)


if __name__ == "__main__":
    unittest.main()
