"""Check numerical values and fixed scales in activation diagrams."""

import tempfile
import unittest
from pathlib import Path
from xml.etree.ElementTree import fromstring

from synapse.network import DenseNetwork
from synapse.visualisation.activation_plot import (
    render_activations_svg, save_activations_svg,
)

NS = {"s": "http://www.w3.org/2000/svg"}


class ActivationPlotTests(unittest.TestCase):
    def test_values_and_scales(self):
        network = DenseNetwork(2, 2)
        network.input_weights = [[1.0, 0.0], [-1.0, 0.0]]
        network.output_weights = [0.0, 0.0]
        for inputs in ([2.0, 0.0], [0.0, 0.0]):
            with self.subTest(inputs=inputs):
                hidden, output = network.activations(inputs)
                root = fromstring(render_activations_svg(network, inputs))
                groups = root.findall("s:g", NS)
                expected = (*inputs, *hidden, output)
                self.assertEqual(len(groups), len(expected))
                for i, (group, value) in enumerate(zip(groups, expected)):
                    self.assertEqual(float(group.attrib["data-value"]), value)
                    rect = group.find("s:rect", NS)
                    self.assertAlmostEqual(float(rect.attrib["fill-opacity"]),
                                           0 if i < 2 else abs(value) * 0.25)
                    if i >= 2 and value < 0:
                        self.assertEqual(rect.attrib["fill"], "#a34b19")
                self.assertEqual(root.attrib["role"], "img")

    def test_save_and_invalid_input(self):
        network = DenseNetwork(2, 2)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plots" / "activations.svg"
            with self.assertRaises(ValueError):
                save_activations_svg(network, [1.0], path)
            self.assertFalse(path.exists())
            self.assertEqual(save_activations_svg(network, [1.0, 0.0], path), path)
            self.assertEqual(path.read_text(encoding="utf-8"),
                             render_activations_svg(network, [1.0, 0.0]))

    def test_size_limit(self):
        with self.assertRaises(ValueError):
            render_activations_svg(DenseNetwork(2, 33), [0.0, 0.0])
