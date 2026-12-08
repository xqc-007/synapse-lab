"""Check the public activation inspection API."""

import math
import unittest

from synapse.network import DenseNetwork


class ActivationTests(unittest.TestCase):
    def test_known_forward_values(self):
        network = DenseNetwork(2, 2)
        network.input_weights = [[1.0, -1.0], [0.0, 2.0]]
        network.hidden_biases = [0.5, -0.5]
        network.output_weights = [2.0, -1.0]
        network.output_bias = 0.25
        inputs = [1.0, 0.5]
        expected = (math.tanh(1.0), math.tanh(0.5))
        hidden, output = network.activations(inputs)
        self.assertIsInstance(hidden, tuple)
        for actual, target in zip(hidden, expected):
            self.assertAlmostEqual(actual, target)
        self.assertEqual(len(hidden), 2)
        self.assertAlmostEqual(output, 1 / (1 + math.exp(
            -(2 * expected[0] - expected[1] + 0.25)
        )))
        self.assertEqual(output, network.predict(inputs))

    def test_inspection_does_not_change_parameters(self):
        network = DenseNetwork(2, 3)
        before = repr(vars(network))
        network.activations([0.0, 1.0])
        self.assertEqual(repr(vars(network)), before)

    def test_invalid_inputs(self):
        network = DenseNetwork(2, 3)
        for inputs in ([1.0], [float("nan"), 0.0]):
            with self.subTest(inputs=inputs):
                with self.assertRaises(ValueError):
                    network.activations(inputs)


if __name__ == "__main__":
    unittest.main()
