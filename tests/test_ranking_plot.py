"""Regression checks for scientific ranking plots."""

import unittest
from xml.etree.ElementTree import fromstring

from synapse.visualisation.ranking_plot import (
    render_roc_svg, render_precision_recall_svg,
)


class RankingPlotTests(unittest.TestCase):
    def test_roc_perfect_ranking(self):
        root = fromstring(render_roc_svg([0, 1], [0.1, 0.9]))
        curve = root.find(".//{*}polyline[@id='curve']")
        self.assertEqual(curve.attrib["points"],
                         "60.000000,380.000000 60.000000,40.000000 400.000000,40.000000")
        self.assertIn("ROC-AUC = 1.0000", "".join(root.itertext()))

    def test_precision_recall_steps(self):
        root = fromstring(render_precision_recall_svg([0, 1], [0.9, 0.1]))
        curve = root.find(".//{*}polyline[@id='curve']")
        self.assertTrue(curve.attrib["points"].endswith("400.000000,210.000000"))
        self.assertIn("Average precision = 0.5000", "".join(root.itertext()))

    def test_invalid_datasets(self):
        with self.assertRaises(ValueError):
            render_roc_svg([1], [0.5])
        with self.assertRaises(ValueError):
            render_precision_recall_svg([0], [0.5])
