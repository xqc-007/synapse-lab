"""Render actual dense-network connection weights as a standalone SVG."""

from pathlib import Path

from synapse.checkpoint import snapshot_network
from synapse.network import DenseNetwork


def render_weights_svg(network: DenseNetwork) -> str:
    """Use a shared absolute-weight scale across both layers; omit biases."""
    state = snapshot_network(network)
    inputs, hidden = state["input_size"], state["hidden_size"]
    if max(inputs, hidden) > 32:
        raise ValueError("Weight diagrams support at most 32 units per layer.")
    edges = [
        (0, i, 1, j, float(w))
        for j, row in enumerate(state["input_weights"])
        for i, w in enumerate(row)
    ] + [
        (1, j, 2, 0, float(w))
        for j, w in enumerate(state["output_weights"])
    ]
    scale = max(abs(edge[-1]) for edge in edges)
    width, height = 720, max(320, 120 + 38 * max(inputs, hidden))
    counts = (inputs, hidden, 1)
    xs = (100, 360, 620)

    def y(layer, unit):
        return 65 + (height - 140) * (unit + 0.5) / counts[layer]

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" '
        'role="img" aria-labelledby="weight-title weight-desc">',
        '<title id="weight-title">Network connection weights</title>',
        '<desc id="weight-desc">Positive weights are solid blue, negative '
        'weights dashed orange, and zero weights dotted grey. Thickness '
        'scales with absolute weight across both layers. Biases omitted.</desc>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    for a, i, b, j, weight in edges:
        colour = "#245a81" if weight > 0 else "#a34b19" if weight < 0 else "#9ca3af"
        dash = "" if weight > 0 else ' stroke-dasharray="5 3"' if weight < 0 else ' stroke-dasharray="1 4"'
        thickness = 0.5 + 3.5 * (abs(weight) / scale if scale else 0)
        parts.append(
            f'<line x1="{xs[a]}" y1="{y(a, i):.2f}" '
            f'x2="{xs[b]}" y2="{y(b, j):.2f}" stroke="{colour}" '
            f'stroke-width="{thickness:.6f}"{dash}>'
            f'<title>Layer {a + 1} unit {i + 1} to layer {b + 1} '
            f'unit {j + 1}: {weight!r}</title></line>'
        )
    for layer, name in enumerate(("Input", "Hidden (tanh)", "Output (sigmoid)")):
        parts.append(f'<text x="{xs[layer]}" y="35" text-anchor="middle" '
                     f'font-size="14" fill="#111827">{name}</text>')
        for unit in range(counts[layer]):
            cy = y(layer, unit)
            parts.append(f'<circle cx="{xs[layer]}" cy="{cy:.2f}" r="10" '
                         'fill="#ffffff" stroke="#374151"/>')
            parts.append(f'<text x="{xs[layer]}" y="{cy + 3:.2f}" '
                         f'text-anchor="middle" font-size="9">{unit + 1}</text>')
    parts.append(f'<text x="24" y="{height - 38}" font-size="12" fill="#374151">'
                 'Solid: positive | Dashed: negative | Dotted: zero</text>')
    parts.append(f'<text x="24" y="{height - 18}" font-size="12" fill="#374151">'
                 f'Maximum absolute weight: {scale:.6g} | Biases omitted</text>')
    parts.append('</svg>')
    return "\n".join(parts) + "\n"


def save_weights_svg(network: DenseNetwork, destination: str | Path) -> Path:
    """Write the weight diagram and return its path."""
    payload = render_weights_svg(network)
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload, encoding="utf-8")
    return path
