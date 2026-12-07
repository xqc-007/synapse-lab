import unittest
import xml.etree.ElementTree as ET

from synapse.network import DenseNetwork
from synapse.visualisation.weight_plot import render_weights_svg


class WeightPlotTests(unittest.TestCase):
    def test_signed_weights_share_scale(self):
        network = DenseNetwork(2, 1)
        network.input_weights = [[2.0, -1.0]]
        network.output_weights = [0.0]
        root = ET.fromstring(render_weights_svg(network))
        ns = {"s": "http://www.w3.org/2000/svg"}
        edges = root.findall("s:line", ns)
        self.assertEqual(len(edges), 3)
        self.assertEqual([float(e.get("stroke-width")) for e in edges],
                         [4.0, 2.25, 0.5])
        self.assertIsNone(edges[0].get("stroke-dasharray"))
        self.assertEqual(edges[1].get("stroke-dasharray"), "5 3")
        self.assertEqual(edges[2].get("stroke-dasharray"), "1 4")
        self.assertTrue(edges[1].find("s:title", ns).text.endswith("-1.0"))

    def test_all_zero_weights(self):
        network = DenseNetwork(1, 1)
        network.input_weights = [[0.0]]
        network.output_weights = [0.0]
        root = ET.fromstring(render_weights_svg(network))
        edges = root.findall("{http://www.w3.org/2000/svg}line")
        self.assertEqual(len(edges), 2)
        self.assertTrue(all(float(e.get("stroke-width")) == 0.5 for e in edges))

    def test_invalid_weights_and_large_layers(self):
        network = DenseNetwork(1, 1)
        network.output_weights = [float("nan")]
        with self.assertRaises(ValueError):
            render_weights_svg(network)
        with self.assertRaises(ValueError):
            render_weights_svg(DenseNetwork(33, 1))
