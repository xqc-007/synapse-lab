"""Checks for standalone SVG loss charts."""

import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

from synapse.experiments.history import Metric
from synapse.visualisation.loss_plot import render_loss_svg, save_loss_svg


class LossPlotTests(unittest.TestCase):
    def test_renders_accessible_svg(self):
        svg = render_loss_svg([Metric(0, 0.25), Metric(10, 0.1)])
        root = ET.fromstring(svg)
        self.assertTrue(root.tag.endswith("svg"))
        self.assertIn("Training epoch", svg)
        self.assertIn("Mean squared error", svg)
        ns = {"svg": "http://www.w3.org/2000/svg"}
        self.assertEqual(root.get("role"), "img")
        self.assertEqual(root.get("aria-labelledby"), "chart-title chart-desc")
        self.assertEqual(root.find("svg:title", ns).get("id"), "chart-title")
        self.assertEqual(root.find("svg:desc", ns).get("id"), "chart-desc")

        # Data values need not coincide with the padded axis tick labels.
        line = root.find("svg:polyline", ns)
        points = [tuple(map(float, pair.split(",")))
                  for pair in line.get("points").split()]
        self.assertEqual(len(points), 2)
        for (x, y), epoch, loss in zip(points, (0, 10), (0.25, 0.1)):
            self.assertAlmostEqual(x, 86 + 604 * epoch / 10, places=2)
            self.assertAlmostEqual(y, 345 - 300 * loss / 0.2625, places=2)

    def test_single_point_and_zero_loss(self):
        root = ET.fromstring(render_loss_svg([Metric(0, 0.0)]))
        self.assertTrue(root.tag.endswith("svg"))

    def test_rejects_invalid_data(self):
        for points in (
            [],
            [Metric(1, -0.1)],
            [Metric(0, float("nan"))],
            [Metric(3, 0.2), Metric(2, 0.1)],
            [Metric(2, 0.2), Metric(2, 0.1)],
        ):
            with self.subTest(points=points):
                with self.assertRaises(ValueError):
                    render_loss_svg(points)
        with self.assertRaises(ValueError):
            render_loss_svg([Metric(0, 0.1)], width=100)

    def test_writes_svg(self):
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "plots" / "loss.svg"
            saved = save_loss_svg([Metric(0, 0.2)], destination)
            self.assertEqual(saved, destination)
            self.assertTrue(saved.is_file())
            ET.parse(saved)


if __name__ == "__main__":
    unittest.main()
