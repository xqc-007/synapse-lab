"""Reproducible holdout partitions for supervised experiments."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class HoldoutSplit:
    training_indices: tuple[int, ...]
    evaluation_indices: tuple[int, ...]


def split_indices(
    sample_count: int, *, evaluation_fraction: float = 0.2, seed: int = 7
) -> HoldoutSplit:
    """Partition row indices without replacement, preserving order within each set.

    The evaluation size is rounded up. Both partitions must be non-empty.
    This is a random row split, not a stratified, grouped or temporal split.
    """
    if type(sample_count) is not int or sample_count < 2:
        raise ValueError("At least two samples are required.")
    if type(seed) is not int:
        raise ValueError("The seed must be an integer.")
    if not math.isfinite(evaluation_fraction) or not 0 < evaluation_fraction < 1:
        raise ValueError("The evaluation fraction must be between zero and one.")
    evaluation_count = math.ceil(sample_count * evaluation_fraction)
    if evaluation_count >= sample_count:
        raise ValueError("The evaluation fraction leaves no training samples.")

    indices = list(range(sample_count))
    random.Random(seed).shuffle(indices)
    return HoldoutSplit(
        training_indices=tuple(sorted(indices[evaluation_count:])),
        evaluation_indices=tuple(sorted(indices[:evaluation_count])),
    )
