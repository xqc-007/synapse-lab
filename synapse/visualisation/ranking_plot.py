"""Scientific ROC and precision-recall SVG exports."""

from typing import Sequence
from xml.etree.ElementTree import Element, SubElement, tostring

from synapse.metrics import roc_curve, roc_auc, precision_recall_curve, average_precision


def _render(points, title, xlabel, ylabel, score, baseline, stepped):
    root = Element("svg", {"xmlns": "http://www.w3.org/2000/svg",
                           "viewBox": "0 0 480 440", "role": "img",
                           "aria-label": title})
    SubElement(root, "title").text = title
    SubElement(root, "desc").text = f"{score}; reference baseline shown dashed."
    SubElement(root, "rect", x="0", y="0", width="480", height="440", fill="white")

    def xy(x, y):
        return f"{60 + 340*x:.6f},{380 - 340*y:.6f}"

    def label(x, y, value, **attrs):
        SubElement(root, "text", {"x": str(x), "y": str(y), "fill": "#24303a",
                                  "font-size": "12", **attrs}).text = value

    for i in range(6):
        v = i / 5
        for a, b in ((xy(v, 0), xy(v, 1)), (xy(0, v), xy(1, v))):
            SubElement(root, "polyline", points=f"{a} {b}", fill="none", stroke="#dddddd")
        label(60 + 340*v, 397, f"{v:.1f}", **{"text-anchor": "middle"})
        label(50, 384 - 340*v, f"{v:.1f}", **{"text-anchor": "end"})
    SubElement(root, "polyline", points=f"{xy(*baseline[0])} {xy(*baseline[1])}",
               fill="none", stroke="#777777", **{"stroke-dasharray": "5 4"})
    coords = [xy(*points[0])]
    for previous, current in zip(points, points[1:]):
        if stepped:
            coords.append(xy(previous[0], current[1]))
        coords.append(xy(*current))
    SubElement(root, "polyline", id="curve", points=" ".join(coords),
               fill="none", stroke="#245a81", **{"stroke-width": "2"})
    label(60, 22, score)
    label(230, 422, xlabel, **{"text-anchor": "middle"})
    label(16, 210, ylabel, transform="rotate(-90 16 210)", **{"text-anchor": "middle"})
    return tostring(root, encoding="unicode")


def render_roc_svg(targets: Sequence[int], probabilities: Sequence[float]) -> str:
    """Plot actual ROC coordinates with a chance reference line."""
    points = roc_curve(targets, probabilities)
    return _render([(p.false_positive_rate, p.true_positive_rate) for p in points],
                   "Receiver operating characteristic", "False positive rate",
                   "True positive rate", f"ROC-AUC = {roc_auc(targets, probabilities):.4f}",
                   ((0, 0), (1, 1)), False)


def render_precision_recall_svg(targets: Sequence[int], probabilities: Sequence[float]) -> str:
    """Plot non-interpolated precision-recall steps and class prevalence."""
    points = precision_recall_curve(targets, probabilities)
    prevalence = sum(targets) / len(targets)
    return _render([(p.recall, p.precision) for p in points],
                   "Precision-recall curve", "Recall", "Precision",
                   f"Average precision = {average_precision(targets, probabilities):.4f}",
                   ((0, prevalence), (1, prevalence)), True)
