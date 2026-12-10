import math
import unittest

from synapse.network import DenseNetwork
from synapse.visualisation.decision_plot import sample_decision_grid


class DecisionGridTests(unittest.TestCase):
    def test_analytic_predictions_and_orientation(self):
        network = DenseNetwork(2, 1)
        network.input_weights = [[1.0, -2.0]]
        network.hidden_biases = [0.25]
        network.output_weights = [2.0]
        network.output_bias = -0.5
        grid = sample_decision_grid(network, (-1, 1), (0, 4), 3)
        self.assertEqual(grid.x, (-1, 0, 1))
        self.assertEqual(grid.y, (0, 2, 4))
        for j, y in enumerate(grid.y):
            for i, x in enumerate(grid.x):
                expected = 1 / (1 + math.exp(-(2 * math.tanh(x - 2*y + 0.25) - 0.5)))
                self.assertAlmostEqual(grid.probabilities[j][i], expected)

    def test_constant_network(self):
        network = DenseNetwork(2, 1)
        network.output_weights = [0.0]
        grid = sample_decision_grid(network, resolution=2)
        self.assertEqual(grid.probabilities, ((0.5, 0.5), (0.5, 0.5)))

    def test_invalid_configuration(self):
        network = DenseNetwork(2, 1)
        for kwargs in (
            {"resolution": 1}, {"resolution": 202}, {"resolution": True},
            {"x_bounds": (1, 1)}, {"y_bounds": (0, math.inf)},
            {"x_bounds": (1, math.nextafter(1, 2)), "resolution": 3},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                sample_decision_grid(network, **kwargs)
        with self.assertRaises(ValueError):
            sample_decision_grid(DenseNetwork(3, 1))
        network.output_bias = math.nan
        with self.assertRaises(ValueError):
            sample_decision_grid(network)


if __name__ == "__main__":
    unittest.main()
