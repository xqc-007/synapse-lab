"""Checks for binary classification diagnostics."""

import unittest

from synapse.metrics import (BinaryMetrics, PrecisionRecallPoint, RocPoint,
                             average_precision, binary_metrics,
                             precision_recall_curve, roc_auc, roc_curve,
                             threshold_sweep)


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


class RocTests(unittest.TestCase):
    def test_perfect_reversed_and_tied_scores(self):
        for scores, expected in (([0, 1], 1), ([1, 0], 0), ([1, 1], 0.5)):
            with self.subTest(scores=scores):
                self.assertEqual(roc_auc([0, 1], scores), expected)

    def test_curve_groups_ties_and_includes_endpoints(self):
        points = roc_curve([0, 1, 0, 1], [1, 1, 0, 0])
        self.assertEqual(points, (
            RocPoint(float('inf'), 0, 0),
            RocPoint(1, 0.5, 0.5),
            RocPoint(0, 1, 1),
        ))

    def test_auc_matches_pairwise_ranking(self):
        positive = [0.1, 0.5, 0.9]
        negative = [0.2, 0.5, 0.8, 1.0]
        expected = sum((p > n) + 0.5 * (p == n)
                       for p in positive for n in negative) / 12
        self.assertAlmostEqual(roc_auc([1]*3 + [0]*4, positive + negative),
                               expected)

    def test_invalid_inputs(self):
        for targets, scores in (([1], [0.5]), ([0], [0.5]), ([], []),
                                ([0, 1], [0.5]), ([0, 1], [0, float('nan')]),
                                ([0, 2], [0, 1])):
            with self.subTest(targets=targets, scores=scores):
                with self.assertRaises(ValueError):
                    roc_curve(targets, scores)


class PrecisionRecallTests(unittest.TestCase):
    def test_tied_scores_and_endpoints(self):
        self.assertEqual(
            precision_recall_curve([0, 1, 0, 1], [1, 1, 0, 0]),
            (PrecisionRecallPoint(float('inf'), 1, 0),
             PrecisionRecallPoint(1, 0.5, 0.5),
             PrecisionRecallPoint(0, 0.5, 1)),
        )

    def test_average_precision_rankings(self):
        for scores, expected in (
            ([0, 1], 1), ([1, 0], 0.5), ([1, 1], 0.5),
        ):
            with self.subTest(scores=scores):
                self.assertEqual(average_precision([0, 1], scores), expected)
        self.assertAlmostEqual(
            average_precision([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 5/6
        )

    def test_all_positive_and_invalid_inputs(self):
        self.assertEqual(average_precision([1, 1], [0, 1]), 1)
        for targets, scores in (
            ([0], [0.5]), ([], []), ([1], []),
            ([1], [float('nan')]), ([1], [1.1]), ([1, 2], [0, 1]),
        ):
            with self.subTest(targets=targets, scores=scores):
                with self.assertRaises(ValueError):
                    average_precision(targets, scores)

    def test_tie_order_invariance(self):
        self.assertEqual(
            average_precision([1, 0, 1], [0.5, 0.5, 0.1]),
            average_precision([0, 1, 1], [0.5, 0.5, 0.1]),
        )
