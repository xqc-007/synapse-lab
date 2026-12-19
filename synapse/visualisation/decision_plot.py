"""Sample a two-feature classifier on a regular decision grid."""

import math
from typing import Iterable
from dataclasses import dataclass

from synapse.checkpoint import snapshot_network
from synapse.network import DenseNetwork
from synapse.metrics import binary_metrics


@dataclass(frozen=True)
class DecisionGrid:
    """Probabilities indexed by ascending y, then ascending x."""

    x: tuple[float, ...]
    y: tuple[float, ...]
    probabilities: tuple[tuple[float, ...], ...]


def sample_decision_grid(
    network: DenseNetwork,
    x_bounds: tuple[float, float] = (0.0, 1.0),
    y_bounds: tuple[float, float] = (0.0, 1.0),
    resolution: int = 51,
) -> DecisionGrid:
    """Sample actual predictions, including both endpoints of each axis."""
    if network.input_size != 2:
        raise ValueError("Decision grids require exactly two input features.")
    if type(resolution) is not int or not 2 <= resolution <= 201:
        raise ValueError("Resolution must be an integer between 2 and 201.")
    snapshot_network(network)

    def axis(bounds):
        low, high = bounds
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError("Axis bounds must be finite and increasing.")
        values = tuple(
            low * (1 - i / (resolution - 1)) + high * (i / (resolution - 1))
            for i in range(resolution)
        )
        if any(a >= b for a, b in zip(values, values[1:])):
            raise ValueError("Axis spacing is too small for floating-point precision.")
        return values

    x, y = axis(x_bounds), axis(y_bounds)
    rows = tuple(tuple(network.predict((a, b)) for a in x) for b in y)
    if not all(math.isfinite(p) and 0 <= p <= 1 for row in rows for p in row):
        raise ValueError("Grid predictions must be finite probabilities.")
    return DecisionGrid(x, y, rows)


def render_decision_svg(
    grid: DecisionGrid, *, threshold: float | None = None,
    observations: Iterable[tuple[float, float, int]] = (),
    observation_network: DenseNetwork | None = None,
) -> str:
    """Render probabilities, contours and labelled observations.

    Supply the same unchanged network used to sample the grid to evaluate
    observations directly. Diagnostics require an explicit threshold.
    """
    from xml.etree.ElementTree import Element, SubElement, tostring

    _validate_grid(grid)
    if observation_network is not None:
        if threshold is None:
            raise ValueError("Observation diagnostics require an explicit threshold.")
        if observation_network.input_size != 2:
            raise ValueError("Observation diagnostics require two input features.")
        snapshot_network(observation_network)
    samples = []
    for x, y, target in observations:
        if not (math.isfinite(x) and math.isfinite(y)
                and grid.x[0] <= x <= grid.x[-1]
                and grid.y[0] <= y <= grid.y[-1]):
            raise ValueError("Observations must be finite and within the plot bounds.")
        if type(target) is not int or target not in (0, 1):
            raise ValueError("Observation labels must be integers zero or one.")
        probability = None if observation_network is None else observation_network.predict((x, y))
        if probability is not None and not (math.isfinite(probability) and 0 <= probability <= 1):
            raise ValueError("Observation predictions must be finite probabilities.")
        samples.append((x, y, target, probability))
    nx, ny = len(grid.x), len(grid.y)
    segments = () if threshold is None else decision_segments(grid, threshold)

    root = Element("svg", {"xmlns": "http://www.w3.org/2000/svg",
                           "viewBox": "0 0 640 560", "role": "img",
                           "aria-labelledby": "decision-title decision-desc"})
    SubElement(root, "title", id="decision-title").text = "Decision surface"
    SubElement(root, "desc", id="decision-desc").text = (
        "Sampled class-one probabilities, white at zero and blue at one. "
        "The vertical axis increases upwards; cells are nearest-sample regions."
    )
    if threshold is not None:
        root.find("desc").text += (
            f" Orange lines approximate the decision boundary at threshold {threshold}."
        )
    SubElement(root, "rect", width="640", height="560", fill="white")

    def label(x, y, value, anchor="middle"):
        SubElement(root, "text", {"x": str(x), "y": str(y),
                   "text-anchor": anchor, "font-size": "12",
                   "fill": "#111827"}).text = value

    def edges(i, n):
        return max(0, (i - 0.5)/(n-1)), min(1, (i + 0.5)/(n-1))

    for j, row in enumerate(grid.probabilities):
        bottom, top = edges(j, ny)
        for i, p in enumerate(row):
            left, right = edges(i, nx)
            SubElement(root, "rect", {
                "x": str(100 + 400*left), "y": str(40 + 400*(1-top)),
                "width": str(400*(right-left)), "height": str(400*(top-bottom)),
                "fill": "#245a81", "fill-opacity": str(p),
                "data-x-index": str(i), "data-y-index": str(j),
                "data-probability": repr(float(p)),
            })
    def fraction(value, axis):
        # Scale first to avoid overflow for large opposite-sign bounds.
        scale = max(abs(axis[0]), abs(axis[-1]))
        low, high = axis[0] / scale, axis[-1] / scale
        return (value / scale - low) / (high - low)

    if threshold is not None:
        group = SubElement(root, "g", {"data-threshold": repr(float(threshold)),
                                       "stroke": "#a34b19", "stroke-width": "2"})
        for (ax, ay), (bx, by) in segments:
            SubElement(group, "line", {
                "x1": str(100 + 400 * fraction(ax, grid.x)),
                "y1": str(440 - 400 * fraction(ay, grid.y)),
                "x2": str(100 + 400 * fraction(bx, grid.x)),
                "y2": str(440 - 400 * fraction(by, grid.y)),
            })
        label(500, 25, f"Boundary: p = {threshold:.6g}", "end")
    if samples:
        root.find("desc").text += (
            " Labelled observations: circles for class zero, squares for class one."
        )
        observations_group = SubElement(root, "g", {"data-observations": str(len(samples))})
        for x, y, target, probability in samples:
            px = 100 + 400 * fraction(x, grid.x)
            py = 440 - 400 * fraction(y, grid.y)
            attrs = {"data-target": str(target), "data-x": repr(float(x)),
                     "data-y": repr(float(y)), "stroke": "#111827",
                     "stroke-width": "1.5", "fill": "white" if target == 0 else "#111827"}
            if probability is not None:
                predicted = int(probability >= threshold)
                correct = predicted == target
                attrs.update({"data-observation-probability": repr(float(probability)),
                              "data-predicted": str(predicted),
                              "data-correct": str(correct).lower()})
                if not correct:
                    attrs.update({"stroke": "#a34b19", "stroke-width": "3",
                                  "stroke-dasharray": "2 1"})
            if target == 0:
                marker = SubElement(observations_group, "circle", attrs,
                                    cx=str(px), cy=str(py), r="4")
            else:
                marker = SubElement(observations_group, "rect", attrs,
                                    x=str(px-4), y=str(py-4), width="8", height="8")
            SubElement(marker, "title").text = f"({x}, {y}): class {target}"
            if probability is not None:
                marker.find("title").text += f"; predicted {predicted}, p = {probability:.6g}"
        label(510, 475, "Circle: class 0", "start")
        label(510, 490, "Square: class 1", "start")
        if observation_network is not None:
            root.find("desc").text += " Dashed orange outlines indicate incorrect predictions."
            label(510, 505, "Dashed: error", "start")
            evaluation = binary_metrics(
                [target for _, _, target, _ in samples],
                [probability for _, _, _, probability in samples],
                threshold,
            )
            tn, fp = evaluation.true_negative, evaluation.false_positive
            fn, tp = evaluation.false_negative, evaluation.true_positive
            for name, count in (("tn", tn), ("fp", fp), ("fn", fn), ("tp", tp)):
                observations_group.set(f"data-{name}", str(count))
            correct_count = tn + tp
            observations_group.set("data-correct-count", str(correct_count))
            observations_group.set("data-incorrect-count", str(len(samples) - correct_count))
            accuracy = evaluation.accuracy
            observations_group.set("data-accuracy", repr(accuracy))
            summary = f"Accuracy: {correct_count}/{len(samples)} ({accuracy:.1%})"
            label(100, 475, summary, "start")
            label(100, 490, f"TN: {tn}  FP: {fp}  FN: {fn}  TP: {tp}", "start")
            root.find("desc").text += (
                f" True negatives: {tn}; false positives: {fp}; "
                f"false negatives: {fn}; true positives: {tp}."
            )
            root.find("desc").text += " " + summary + "."
            # Undefined ratios are not equivalent to zero performance.
            metrics = (
                ("precision", "Precision", evaluation.precision),
                ("recall", "Recall", evaluation.recall),
                ("specificity", "Specificity", evaluation.specificity),
                ("f1", "F1", evaluation.f1),
            )
            descriptions = []
            for name, title, value in metrics:
                observations_group.set(
                    f"data-{name}", "undefined" if value is None else repr(value)
                )
                descriptions.append(
                    f"{title}: " + ("undefined" if value is None else f"{value:.1%}")
                )
            root.find("desc").text += " " + "; ".join(descriptions) + "."
    SubElement(root, "rect", x="100", y="40", width="400", height="400",
               fill="none", stroke="#374151")
    for i in (0, nx-1):
        label(100 + 400*i/(nx-1), 458, format(grid.x[i], ".6g"))
    for j in (0, ny-1):
        label(94, 444 - 400*j/(ny-1), format(grid.y[j], ".6g"), "end")
    label(300, 480, "Input feature 1")
    label(100, 25, "Input feature 2", "start")
    for i in range(20):
        SubElement(root, "rect", x=str(100+20*i), y="500", width="20",
                   height="12", fill="#245a81", **{"fill-opacity": str(i/19)})
    label(100, 530, "0")
    label(500, 530, "1")
    label(300, 548, "Class-one probability")
    return tostring(root, encoding="unicode") + "\n"


def _validate_grid(grid: DecisionGrid) -> None:
    """Validate the shared numerical contract for decision plots."""
    nx, ny = len(grid.x), len(grid.y)
    if not (2 <= nx <= 201 and 2 <= ny <= 201):
        raise ValueError("Grid axes must contain between 2 and 201 samples.")
    for axis in (grid.x, grid.y):
        if not all(math.isfinite(v) for v in axis) or any(
            a >= b for a, b in zip(axis, axis[1:])
        ):
            raise ValueError("Grid axes must be finite and increasing.")
        # The sampler produces regular axes; reject non-uniform external grids.
        scale = max(abs(axis[0]), abs(axis[-1]))
        low, high = axis[0] / scale, axis[-1] / scale
        if any(not math.isclose(v / scale, low + (high - low) * i / (len(axis)-1),
                                rel_tol=1e-9, abs_tol=1e-12)
               for i, v in enumerate(axis)):
            raise ValueError("Grid axes must be regularly spaced.")
    if len(grid.probabilities) != ny or any(
        len(row) != nx or not all(math.isfinite(p) and 0 <= p <= 1 for p in row)
        for row in grid.probabilities
    ):
        raise ValueError("Grid probabilities must match the axes and lie in [0, 1].")


def decision_segments(grid: DecisionGrid, threshold: float = 0.5):
    """Return line segments in feature coordinates using marching squares.

    Equality belongs to the upper class. Ambiguous saddle cells use the
    bilinear centre value to choose connectivity. Segments approximate
    the sampled surface rather than exact network level sets.
    """
    _validate_grid(grid)
    if not math.isfinite(threshold) or not 0 < threshold < 1:
        raise ValueError("Threshold must lie strictly between zero and one.")
    segments = []
    for j in range(len(grid.y) - 1):
        for i in range(len(grid.x) - 1):
            points = ((grid.x[i], grid.y[j]), (grid.x[i+1], grid.y[j]),
                      (grid.x[i+1], grid.y[j+1]), (grid.x[i], grid.y[j+1]))
            values = (grid.probabilities[j][i], grid.probabilities[j][i+1],
                      grid.probabilities[j+1][i+1], grid.probabilities[j+1][i])
            above = tuple(v >= threshold for v in values)
            crossings = {}
            for a in range(4):
                b = (a + 1) % 4
                if above[a] == above[b]:
                    continue
                t = (threshold - values[a]) / (values[b] - values[a])
                crossings[a] = tuple(
                    (1-t)*u + t*v for u, v in zip(points[a], points[b])
                )
            if len(crossings) == 2:
                pairs = (tuple(crossings),)
            elif len(crossings) == 4:
                centre_above = sum(values) / 4 >= threshold
                pairs = ((0, 1), (2, 3)) if centre_above == above[0] else ((3, 0), (1, 2))
            else:
                continue
            for a, b in pairs:
                if crossings[a] != crossings[b]:
                    segments.append((crossings[a], crossings[b]))
    return tuple(segments)
