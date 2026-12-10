"""Sample a two-feature classifier on a regular decision grid."""

import math
from dataclasses import dataclass

from synapse.checkpoint import snapshot_network
from synapse.network import DenseNetwork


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
