# Model checkpoints

A checkpoint stores the parameters of a `DenseNetwork`, not an entire experiment. The format is UTF-8 JSON and requires no third-party packages.

## Save and restore

```python
from synapse.network import DenseNetwork
from synapse.checkpoint import save_network, load_network

network = DenseNetwork(2, 3, seed=7)
network.train_step([([0.0, 1.0], 1.0)])
save_network(network, "model.json")
restored = load_network("model.json")
assert restored.predict([0.0, 1.0]) == network.predict([0.0, 1.0])
```

## Version 1 schema

For `I` input features and `H` hidden units:

| Field | Type or shape | Meaning |
| --- | --- | --- |
| `version` | integer, 1 | Schema version |
| `input_size` | positive integer | I |
| `hidden_size` | positive integer | H |
| `learning_rate` | positive finite number | Batch gradient descent step size |
| `input_weights` | H × I array | Hidden unit first, input feature second |
| `hidden_biases` | H numbers | Hidden-layer offsets |
| `output_weights` | H numbers | Hidden-to-output coefficients |
| `output_bias` | number | Output offset |

All parameters must be finite. The hidden activation is tanh and the single output activation is sigmoid. These are implicit in version 1, not configurable fields. Loading rejects unsupported versions and incompatible dimensions. Restored parameter lists are independent of the source snapshot.

## File behaviour and limitations

The destination parent directory must already exist. Saving validates parameters before writing, creates a temporary file in the destination directory, flushes and synchronises its contents, then replaces the destination. Existing files may be overwritten. A failed replacement normally leaves the original intact; the temporary file is cleaned up on ordinary exceptions. The parent directory is not synchronised, so durability after sudden power loss is not guaranteed. Replacement may change file permissions. Concurrent writers are not coordinated.

Checkpoints do not store datasets, epoch counts, loss history or random generator state. The current full-batch optimiser has no momentum state; continued training requires the caller to supply the same samples and training procedure. Keep experiment metadata separately. Only load files from trusted sources: JSON is not executable serialisation, but oversized files can still exhaust resources.
