import unittest
from xml.etree.ElementTree import fromstring

from synapse.visualisation.decision_plot import DecisionGrid, render_decision_svg


class DecisionSvgTests(unittest.TestCase):
    def test_orientation_and_fixed_scale(self):
        grid = DecisionGrid((0., 1.), (-1., 1.), ((0., .25), (.75, 1.)))
        root = fromstring(render_decision_svg(grid))
        cells = {(int(e.attrib["data-x-index"]), int(e.attrib["data-y-index"])): e
                 for e in root.iter() if "data-probability" in e.attrib}
        self.assertEqual(len(cells), 4)
        self.assertGreater(float(cells[0, 0].attrib["y"]),
                           float(cells[0, 1].attrib["y"]))
        self.assertLess(float(cells[0, 0].attrib["x"]),
                        float(cells[1, 0].attrib["x"]))
        for (i, j), cell in cells.items():
            self.assertEqual(float(cell.attrib["fill-opacity"]), grid.probabilities[j][i])
            self.assertEqual(float(cell.attrib["data-probability"]), grid.probabilities[j][i])
            self.assertEqual(float(cell.attrib["width"]), 200.)

    def test_invalid_grids(self):
        for grid in (
            DecisionGrid((0., 1.), (0., 1.), ((0., 1.),)),
            DecisionGrid((0., 1.), (0., 1.), ((0., 1.), (0., float("nan")))),
            DecisionGrid((0., .1, 1.), (0., 1.), ((0., 0., 0.), (0., 0., 0.))),
        ):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                render_decision_svg(grid)

    def test_threshold_overlay(self):
        grid = DecisionGrid((2., 6.), (-3., 5.), ((0., 0.), (1., 1.)))
        root = fromstring(render_decision_svg(grid, threshold=.25))
        group = next(e for e in root.iter() if "data-threshold" in e.attrib)
        self.assertEqual(float(group.attrib["data-threshold"]), .25)
        self.assertEqual(len(group), 1)
        line = group[0].attrib
        self.assertEqual({float(line["x1"]), float(line["x2"])}, {100., 500.})
        self.assertAlmostEqual(float(line["y1"]), 340.)
        self.assertAlmostEqual(float(line["y2"]), 340.)
        self.assertIn("Boundary: p = 0.25", [e.text for e in root.iter()])
        default = fromstring(render_decision_svg(grid))
        self.assertFalse(any("data-threshold" in e.attrib for e in default.iter()))

    def test_invalid_threshold(self):
        grid = DecisionGrid((0., 1.), (0., 1.), ((0., 1.), (0., 1.)))
        for threshold in (0., 1., float("nan")):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                render_decision_svg(grid, threshold=threshold)
