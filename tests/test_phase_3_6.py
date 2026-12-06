"""Focused checks for Phase 3.6 confusion, calibration and failure rankings."""

import unittest

import numpy as np

from reclaim_ai.phase_3_6 import analyze


class EvaluationMetricsTest(unittest.TestCase):
    def test_metrics_and_ranked_examples(self):
        labels = np.array([0, 0, 0, 1])
        logits = np.log([[.8, .2], [.4, .6], [.7, .3], [.1, .9]])
        result = analyze(labels, logits, ["a", "b"])
        np.testing.assert_array_equal(result["matrix"], [[2, 1], [0, 1]])
        test = result["test"]
        self.assertEqual(test["samples"], 4)
        self.assertEqual(test["correct"], 3)
        self.assertAlmostEqual(test["balanced_accuracy"], (2 / 3 + 1) / 2)
        self.assertAlmostEqual(test["macro_precision"], .75)
        self.assertAlmostEqual(test["macro_f1"], (.8 + 2 / 3) / 2)
        self.assertAlmostEqual(test["weighted_f1"], (3 * .8 + 2 / 3) / 4)
        calibration = result["calibration"]
        self.assertEqual(sum(row["count"] for row in calibration["bins"]), 4)
        self.assertAlmostEqual(calibration["ece"], .30)
        self.assertAlmostEqual(calibration["multiclass_brier"], .25)
        self.assertAlmostEqual(calibration["nll"], -np.log([.8, .4, .7, .9]).mean())
        error = result["error"]
        self.assertEqual(error["confusions"], [{"actual": "a", "predicted": "b", "count": 1}])
        self.assertEqual(error["highest_confidence_errors"][0]["test_manifest_row_zero_based"], 1)
        self.assertEqual(error["lowest_confidence_examples"][0]["test_manifest_row_zero_based"], 1)

    def test_extreme_scores_remain_finite_and_include_right_endpoint(self):
        result = analyze(np.array([0, 1]), np.array([[-1000, 1000], [-1000, 1000]]), ["a", "b"])
        calibration = result["calibration"]
        self.assertEqual(calibration["bins"][-1]["count"], 2)
        self.assertEqual(calibration["ece"], .5)
        self.assertEqual(calibration["nll"], 1000)

    def test_missing_canonical_class_fails_validation(self):
        with self.assertRaisesRegex(ValueError, "canonical class"):
            analyze(np.array([0]), np.array([[1, 0]]), ["a", "b"])
