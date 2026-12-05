"""Versioned JSON-compatible snapshots of dense network parameters."""

import json
import math
import os
import tempfile
from pathlib import Path

from synapse.network import DenseNetwork


def _number(value):
    if type(value) not in (int, float):
        raise ValueError("Parameters must be finite numbers.")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("Parameters must be finite numbers.") from exc
    if not math.isfinite(value):
        raise ValueError("Parameters must be finite numbers.")
    return value


def _vector(values, size):
    if not isinstance(values, list) or len(values) != size:
        raise ValueError("Parameter dimensions do not match the architecture.")
    return [_number(value) for value in values]


def restore_network(state: dict) -> DenseNetwork:
    """Restore a version-one snapshot without sharing mutable parameter lists."""
    if not isinstance(state, dict) or type(state.get("version")) is not int or state["version"] != 1:
        raise ValueError("Unsupported network snapshot version.")
    try:
        inputs, hidden = state["input_size"], state["hidden_size"]
        if any(type(size) is not int or size <= 0 for size in (inputs, hidden)):
            raise ValueError("Layer sizes must be positive integers.")
        rate = _number(state["learning_rate"])
        rows = state["input_weights"]
        if not isinstance(rows, list) or len(rows) != hidden:
            raise ValueError("Parameter dimensions do not match the architecture.")
        weights = [_vector(row, inputs) for row in rows]
        biases = _vector(state["hidden_biases"], hidden)
        output = _vector(state["output_weights"], hidden)
        bias = _number(state["output_bias"])
    except KeyError as exc:
        raise ValueError("Incomplete network snapshot.") from exc
    network = DenseNetwork(inputs, hidden, learning_rate=rate)
    network.input_weights = weights
    network.hidden_biases = biases
    network.output_weights = output
    network.output_bias = bias
    return network


def snapshot_network(network: DenseNetwork) -> dict:
    """Capture independent parameter lists suitable for JSON serialisation."""
    state = {
        "version": 1,
        "input_size": network.input_size,
        "hidden_size": network.hidden_size,
        "learning_rate": network.learning_rate,
        "input_weights": [list(row) for row in network.input_weights],
        "hidden_biases": list(network.hidden_biases),
        "output_weights": list(network.output_weights),
        "output_bias": network.output_bias,
    }
    restore_network(state)
    return state


def save_network(network: DenseNetwork, path: str | Path) -> None:
    """Save validated parameters as UTF-8 JSON with atomic replacement."""
    state = snapshot_network(network)
    payload = json.dumps(state, indent=2, allow_nan=False) + "\n"
    destination = Path(path)
    temporary = None
    try:
        # Keep the temporary file on the destination filesystem.
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent,
            prefix=".checkpoint-", suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_network(path: str | Path) -> DenseNetwork:
    """Load a versioned JSON snapshot and validate its parameters."""
    return restore_network(json.loads(Path(path).read_text(encoding="utf-8")))
