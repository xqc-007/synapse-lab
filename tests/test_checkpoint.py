import copy
import json
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from synapse.checkpoint import load_network, restore_network, save_network, snapshot_network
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


    def test_file_round_trip(self):
        network = DenseNetwork(2, 3)
        network.train_step(SAMPLES)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            save_network(network, path)
            restored = load_network(str(path))
            self.assertEqual(snapshot_network(network), snapshot_network(restored))
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["version"], 1)

    def test_invalid_model_files(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            with self.assertRaises(FileNotFoundError):
                load_network(path)
            for payload in ("{", '{"version": 2}', "null"):
                path.write_text(payload, encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_network(path)

    def test_invalid_network_does_not_replace_file(self):
        network = DenseNetwork(2, 3)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            save_network(network, path)
            original = path.read_bytes()
            network.output_bias = float("nan")
            with self.assertRaises(ValueError):
                save_network(network, path)
            self.assertEqual(path.read_bytes(), original)

    def test_failed_replacement_preserves_checkpoint(self):
        network = DenseNetwork(2, 3)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            save_network(network, path)
            original = path.read_bytes()
            network.train_step(SAMPLES)
            with patch("synapse.checkpoint.os.replace", side_effect=OSError("replace failed")):
                with self.assertRaises(OSError):
                    save_network(network, path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_successful_replacement(self):
        network = DenseNetwork(2, 3)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            save_network(network, path)
            network.train_step(SAMPLES)
            save_network(network, path)
            self.assertEqual(snapshot_network(load_network(path)), snapshot_network(network))
            self.assertEqual(list(Path(directory).iterdir()), [path])
