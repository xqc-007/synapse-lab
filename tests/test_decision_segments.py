"""Regression tests for sampled decision contours."""
import unittest

from synapse.visualisation.decision_plot import DecisionGrid, decision_segments


class DecisionSegmentTests(unittest.TestCase):
    def test_linear_surface(self):
        grid = DecisionGrid((2., 6.), (-1., 3.), ((0., 1.), (0., 1.)))
        self.assertEqual(decision_segments(grid, 0.25),
                         (((3., -1.), (3., 3.)),))

    def test_constant_surface(self):
        grid = DecisionGrid((0., 1.), (0., 1.), ((0.5, 0.5), (0.5, 0.5)))
        self.assertEqual(decision_segments(grid), ())

    def test_saddle(self):
        grid = DecisionGrid((0., 1.), (0., 1.), ((1., 0.), (0., 1.)))
        self.assertEqual(decision_segments(grid),
                         (((0.5, 0.), (1., 0.5)), ((0.5, 1.), (0., 0.5))))

    def test_invalid_threshold_and_grid(self):
        grid = DecisionGrid((0., 1.), (0., 1.), ((0., 1.), (0., 1.)))
        for threshold in (0., 1., float("nan")):
            with self.assertRaises(ValueError):
                decision_segments(grid, threshold)
        with self.assertRaises(ValueError):
            decision_segments(DecisionGrid(grid.x, grid.y, ((0., 1.),)))
