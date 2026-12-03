import copy
import json
import unittest

from synapse.checkpoint import restore_network, snapshot_network
from synapse.experiments.xor import SAMPLES
from synapse.network import DenseNetwork


class CheckpointTests(unittest.TestCase):
    def test_round_trip_and_continued_training(self):
        original = DenseNetwork(2, 3)
        for _ in range(20):
            original.train_step(SAMPLES)
        restored = restore_network(json.loads(json.dumps(snapshot_network(original))))
        self.assertEqual(snapshot_network(original), snapshot_network(restored))
        for inputs, _ in SAMPLES:
            self.assertEqual(original.predict(inputs), restored.predict(inputs))
        self.assertEqual(original.train_step(SAMPLES), restored.train_step(SAMPLES))
        self.assertEqual(snapshot_network(original), snapshot_network(restored))

    def test_independent_parameter_lists(self):
        original = DenseNetwork(2, 3)
        state = snapshot_network(original)
        restored = restore_network(state)
        state["input_weights"][0][0] += 1
        self.assertEqual(original.input_weights, restored.input_weights)
        restored.input_weights[0][0] += 2
        self.assertNotEqual(original.input_weights, restored.input_weights)

    def test_invalid_snapshots(self):
        state = snapshot_network(DenseNetwork(2, 3))
        for key, value in (
            ("version", 2), ("version", True), ("input_size", True),
            ("hidden_size", 4), ("learning_rate", 0),
            ("output_bias", float("nan")), ("output_bias", "0"),
            ("output_weights", [1, 2]), ("hidden_biases", [0, 0, True]),
            ("input_weights", [[0], [0], [0]]),
        ):
            with self.subTest(key=key, value=value):
                invalid = copy.deepcopy(state)
                invalid[key] = value
                with self.assertRaises(ValueError):
                    restore_network(invalid)
        del state["output_bias"]
        with self.assertRaises(ValueError):
            restore_network(state)
