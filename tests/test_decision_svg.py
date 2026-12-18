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

    def test_labelled_observations(self):
        grid = DecisionGrid((2., 6.), (-3., 5.), ((0., 0.), (1., 1.)))
        root = fromstring(render_decision_svg(
            grid, threshold=.5, observations=iter(((2., -3., 0), (4., 1., 1)))))
        group = next(e for e in root.iter() if "data-observations" in e.attrib)
        self.assertEqual(len(group), 2)
        self.assertNotIn("data-accuracy", group.attrib)
        for name in ("tn", "fp", "fn", "tp", "precision", "recall", "specificity", "f1"):
            self.assertNotIn(f"data-{name}", group.attrib)
        circle, square = group
        self.assertTrue(circle.tag.endswith("circle"))
        self.assertEqual(circle.attrib["data-target"], "0")
        self.assertAlmostEqual(float(circle.attrib["cx"]), 100.)
        self.assertAlmostEqual(float(circle.attrib["cy"]), 440.)
        self.assertTrue(square.tag.endswith("rect"))
        self.assertEqual(square.attrib["data-target"], "1")
        self.assertAlmostEqual(float(square.attrib["x"]), 296.)
        self.assertAlmostEqual(float(square.attrib["y"]), 236.)
        self.assertEqual(render_decision_svg(grid),
                         render_decision_svg(grid, observations=()))

    def test_invalid_observations(self):
        grid = DecisionGrid((0., 1.), (0., 1.), ((0., 1.), (0., 1.)))
        for sample in ((-1., 0., 0), (0., 2., 1), (float("nan"), 0., 0),
                       (0., 0., 2), (0., 0., True)):
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                render_decision_svg(grid, observations=(sample,))

    def test_observation_diagnostics_use_exact_predictions(self):
        from synapse.network import DenseNetwork
        from synapse.visualisation.decision_plot import sample_decision_grid

        network = DenseNetwork(2, 1)
        network.input_weights = [[1., 0.]]
        network.hidden_biases = [-.25]
        network.output_weights = [2.]
        network.output_bias = 0.
        grid = sample_decision_grid(network, resolution=2)
        root = fromstring(render_decision_svg(
            grid, threshold=.5, observation_network=network,
            observations=((.4, .5, 0), (.25, .5, 1), (.1, .5, 0))))
        group = next(e for e in root.iter() if "data-observations" in e.attrib)
        self.assertEqual([e.attrib["data-predicted"] for e in group], ["1", "1", "0"])
        self.assertEqual([e.attrib["data-correct"] for e in group], ["false", "true", "true"])
        self.assertAlmostEqual(float(group[0].attrib["data-observation-probability"]),
                               network.predict((.4, .5)))
        self.assertEqual({name: group.attrib[f"data-{name}"]
                          for name in ("tn", "fp", "fn", "tp")},
                         {"tn": "1", "fp": "1", "fn": "0", "tp": "1"})
        self.assertIn("TN: 1  FP: 1  FN: 0  TP: 1", [e.text for e in root.iter()])
        for name, expected in (("precision", .5), ("recall", 1.),
                               ("specificity", .5), ("f1", 2/3)):
            self.assertAlmostEqual(float(group.attrib[f"data-{name}"]), expected)
        self.assertEqual(group.attrib["data-correct-count"], "2")
        self.assertEqual(group.attrib["data-incorrect-count"], "1")
        self.assertAlmostEqual(float(group.attrib["data-accuracy"]), 2/3)
        self.assertIn("Accuracy: 2/3 (66.7%)", [e.text for e in root.iter()])
        self.assertIn("stroke-dasharray", group[0].attrib)
        self.assertNotIn("stroke-dasharray", group[1].attrib)
        with self.assertRaises(ValueError):
            render_decision_svg(grid, observation_network=network)

    def test_confusion_counts_include_false_negatives(self):
        from synapse.network import DenseNetwork
        from synapse.visualisation.decision_plot import sample_decision_grid

        network = DenseNetwork(2, 1)
        network.input_weights = [[1., 0.]]
        network.hidden_biases = [-.25]
        network.output_weights = [2.]
        network.output_bias = 0.
        grid = sample_decision_grid(network, resolution=2)
        root = fromstring(render_decision_svg(
            grid, threshold=.5, observation_network=network,
            observations=((.1, .5, 1), (.1, .5, 1), (.4, .5, 0))))
        group = next(e for e in root.iter() if "data-observations" in e.attrib)
        self.assertEqual([group.attrib[f"data-{name}"]
                          for name in ("tn", "fp", "fn", "tp")],
                         ["0", "1", "2", "0"])
        self.assertEqual(float(group.attrib["data-accuracy"]), 0.)

    def test_undefined_classification_ratios(self):
        from synapse.network import DenseNetwork
        from synapse.visualisation.decision_plot import sample_decision_grid

        network = DenseNetwork(2, 1)
        network.input_weights = [[1., 0.]]
        network.hidden_biases = [-.25]
        network.output_weights = [2.]
        network.output_bias = 0.
        grid = sample_decision_grid(network, resolution=2)
        for observations, expected in (
            (((.1, .5, 0),), ("undefined", "undefined", "1.0", "undefined")),
            (((.4, .5, 1),), ("1.0", "1.0", "undefined", "1.0")),
            (((.1, .5, 1),), ("undefined", "0.0", "undefined", "0.0")),
        ):
            with self.subTest(observations=observations):
                root = fromstring(render_decision_svg(
                    grid, threshold=.5, observation_network=network,
                    observations=observations))
                group = next(e for e in root.iter() if "data-observations" in e.attrib)
                self.assertEqual(tuple(group.attrib[f"data-{name}"]
                                       for name in ("precision", "recall", "specificity", "f1")),
                                 expected)
