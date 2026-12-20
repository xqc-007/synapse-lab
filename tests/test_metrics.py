"""Checks for binary classification diagnostics."""

import unittest

from synapse.metrics import BinaryMetrics, binary_metrics, threshold_sweep


class BinaryMetricsTests(unittest.TestCase):
    def test_all_four_outcomes(self):
        result = binary_metrics([1, 0, 0, 1], [0.9, 0.1, 0.8, 0.2])
        self.assertEqual(result, BinaryMetrics(1, 1, 1, 1))
        self.assertEqual(result.accuracy, 0.5)
        self.assertEqual(result.precision, 0.5)
        self.assertEqual(result.recall, 0.5)
        self.assertEqual(result.specificity, 0.5)
        self.assertEqual(result.f1, 0.5)

    def test_threshold_is_inclusive(self):
        self.assertEqual(binary_metrics([1], [0.7], 0.7).accuracy, 1)

    def test_undefined_ratios(self):
        result = binary_metrics([0], [0.1])
        self.assertIsNone(result.precision)
        self.assertIsNone(result.recall)
        self.assertEqual(result.accuracy, 1)

    def test_specificity_and_f1_edge_cases(self):
        for targets, probabilities, specificity, f1 in (
            ([0], [0.1], 1.0, None),
            ([1], [0.9], None, 1.0),
            ([1], [0.1], None, 0.0),
            ([0], [0.9], 0.0, 0.0),
            ([1, 1, 0, 0], [0.9, 0.1, 0.1, 0.1], 1.0, 2/3),
        ):
            with self.subTest(targets=targets, probabilities=probabilities):
                result = binary_metrics(targets, probabilities)
                self.assertEqual(result.specificity, specificity)
                self.assertEqual(result.f1, f1)

    def test_invalid_inputs(self):
        for targets, probabilities, threshold in [
            ([], [], 0.5), ([1], [], 0.5), ([0.5], [0.5], 0.5),
            ([1], [float('nan')], 0.5), ([1], [1.1], 0.5),
            ([1], [0.5], -0.1),
        ]:
            with self.subTest(targets=targets, probabilities=probabilities):
                with self.assertRaises(ValueError):
                    binary_metrics(targets, probabilities, threshold)


    def test_threshold_sweep_matches_independent_counts(self):
        targets = [0, 1, 0, 1, 1, 0]
        probabilities = [0, 1, 0.5, 0.5, 0.2, 0.8]
        thresholds = [0.5, 1, 0, 0.8, 0.5, 0.21]
        expected = tuple(
            (t, binary_metrics(targets, probabilities, t))
            for t in thresholds
        )
        self.assertEqual(threshold_sweep(targets, probabilities, thresholds),
                         expected)

    def test_threshold_sweep_empty_and_invalid_inputs(self):
        self.assertEqual(threshold_sweep([1], [0.5], []), ())
        for thresholds in ([float('nan')], [-0.1], [1.1]):
            with self.assertRaises(ValueError):
                threshold_sweep([1], [0.5], thresholds)
        with self.assertRaises(ValueError):
            threshold_sweep([1], [float('inf')], [])
        with self.assertRaises(ValueError):
            threshold_sweep([], [], [0.5])
