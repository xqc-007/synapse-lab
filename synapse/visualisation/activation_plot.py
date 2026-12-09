"""Render input-dependent activations using fixed mathematical scales."""

from pathlib import Path
from typing import Sequence
from xml.etree.ElementTree import Element, SubElement, tostring

from synapse.checkpoint import snapshot_network
from synapse.network import DenseNetwork


def render_activations_svg(network: DenseNetwork, inputs: Sequence[float]) -> str:
    """Show actual forward values; input features have no colour scale."""
    snapshot_network(network)
    if max(network.input_size, network.hidden_size) > 32:
        raise ValueError("Activation diagrams support at most 32 units per layer.")
    features = tuple(inputs)
    hidden, output = network.activations(features)
    layers = (features, hidden, (output,))
    width = 720
    height = max(300, 120 + 34 * max(map(len, layers)))
    root = Element("svg", {
        "xmlns": "http://www.w3.org/2000/svg", "width": str(width),
        "height": str(height), "viewBox": f"0 0 {width} {height}",
        "role": "img", "aria-labelledby": "activation-title activation-desc",
    })
    SubElement(root, "title", id="activation-title").text = "Network activations"
    SubElement(root, "desc", id="activation-desc").text = (
        "Input values are unscaled. Hidden tanh values use a fixed signed "
        "scale from -1 to 1; sigmoid output uses a fixed scale from 0 to 1."
    )
    SubElement(root, "rect", width="100%", height="100%", fill="#ffffff")

    def label(x, y, value, size="13"):
        SubElement(root, "text", {
            "x": str(x), "y": str(y), "font-size": size,
            "fill": "#111827", "text-anchor": "middle",
        }).text = value

    for layer, (name, values) in enumerate(zip(
        ("Input (unscaled)", "Hidden (tanh)", "Output (sigmoid)"), layers
    )):
        x = (120, 360, 600)[layer]
        label(x, 30, name)
        for index, value in enumerate(values):
            y = 60 + (height - 120) * (index + 0.5) / len(values)
            colour = "#a34b19" if value < 0 else "#245a81"
            opacity = 0.0 if layer == 0 else abs(value)
            group = SubElement(root, "g", {
                "data-layer": str(layer), "data-unit": str(index),
                "data-value": repr(float(value)),
            })
            SubElement(group, "title").text = f"{name} unit {index + 1}: {value!r}"
            SubElement(group, "rect", {
                "x": str(x - 90), "y": str(y - 13), "width": "180",
                "height": "26", "rx": "3", "fill": colour,
                "fill-opacity": str(opacity * 0.25), "stroke": "#9ca3af",
            })
            label(x, y + 4, f"{index + 1}: {value:.6g}")
    label(360, height - 35, "Hidden: orange negative | blue positive | white zero", "12")
    label(360, height - 16, "Output: white 0 to blue 1 | Fixed scales across inputs", "12")
    return tostring(root, encoding="unicode") + "\n"


def save_activations_svg(network: DenseNetwork, inputs: Sequence[float],
                         destination: str | Path) -> Path:
    """Write the activation diagram and return its path."""
    payload = render_activations_svg(network, inputs)
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
    return path
