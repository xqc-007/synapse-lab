"""Reproducible holdout partitions for supervised experiments."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from collections.abc import Sequence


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


def stratified_split_indices(
    labels: Sequence[int], *, evaluation_fraction: float = 0.2, seed: int = 7
) -> HoldoutSplit:
    """Split binary labels while retaining both classes in each partition.

    The total evaluation size is rounded up, as in split_indices.
    Allocate the nearest feasible proportional count to class zero;
    ties favour class zero. Reject sizes that cannot retain both classes.
    """
    if type(seed) is not int:
        raise ValueError("The seed must be an integer.")
    if not math.isfinite(evaluation_fraction) or not 0 < evaluation_fraction < 1:
        raise ValueError("The evaluation fraction must be between zero and one.")
    groups: tuple[list[int], list[int]] = ([], [])
    for index, label in enumerate(labels):
        if type(label) is not int or label not in (0, 1):
            raise ValueError("Labels must be integers zero or one.")
        groups[label].append(index)
    n0, n1 = map(len, groups)
    total = n0 + n1
    count = math.ceil(total * evaluation_fraction)
    if min(n0, n1, count, total - count) < 2:
        raise ValueError("Both partitions must contain both classes.")

    lower = max(1, count - (n1 - 1))
    upper = min(n0 - 1, count - 1)
    # Integer arithmetic avoids floating-point ambiguity at half-way points.
    proportional = (2 * count * n0 + total) // (2 * total)
    count0 = max(lower, min(upper, proportional))
    rng = random.Random(seed)
    training, evaluation = [], []
    for group, size in zip(groups, (count0, count - count0)):
        rng.shuffle(group)
        evaluation.extend(group[:size])
        training.extend(group[size:])
    return HoldoutSplit(tuple(sorted(training)), tuple(sorted(evaluation)))
