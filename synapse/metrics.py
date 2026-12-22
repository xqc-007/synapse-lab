"""Binary classification diagnostics for probability predictions."""

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class BinaryMetrics:
    true_positive: int
    true_negative: int
    false_positive: int
    false_negative: int

    @property
    def accuracy(self) -> float:
        total = (self.true_positive + self.true_negative
                 + self.false_positive + self.false_negative)
        return (self.true_positive + self.true_negative) / total

    @property
    def precision(self) -> float | None:
        total = self.true_positive + self.false_positive
        return self.true_positive / total if total else None

    @property
    def recall(self) -> float | None:
        total = self.true_positive + self.false_negative
        return self.true_positive / total if total else None

    @property
    def specificity(self) -> float | None:
        total = self.true_negative + self.false_positive
        return self.true_negative / total if total else None

    @property
    def f1(self) -> float | None:
        total = 2 * self.true_positive + self.false_positive + self.false_negative
        return 2 * self.true_positive / total if total else None


def binary_metrics(targets: Sequence[int], probabilities: Sequence[float],
                   threshold: float = 0.5) -> BinaryMetrics:
    """Count outcomes; probabilities at the threshold are positive.

    Undefined classification ratios are represented by None, not zero.
    Targets must be hard binary labels rather than soft training targets.
    """
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be finite and between 0 and 1.")
    if len(targets) == 0 or len(targets) != len(probabilities):
        raise ValueError("Provide equally sized, non-empty sequences.")
    tp = tn = fp = fn = 0
    for target, probability in zip(targets, probabilities):
        if target not in (0, 1):
            raise ValueError("Targets must be binary labels.")
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Probabilities must be finite and between 0 and 1.")
        positive = probability >= threshold
        if target == 1:
            tp += int(positive)
            fn += int(not positive)
        else:
            fp += int(positive)
            tn += int(not positive)
    return BinaryMetrics(tp, tn, fp, fn)


def threshold_sweep(targets: Sequence[int], probabilities: Sequence[float],
                    thresholds: Sequence[float]) -> tuple[tuple[float, BinaryMetrics], ...]:
    """Evaluate thresholds in caller order, including duplicates.

    Sort observations once and process equal scores together. The inclusive
    threshold convention matches binary_metrics, including at zero and one.
    """
    baseline = binary_metrics(targets, probabilities, threshold=0)
    requested = tuple(thresholds)
    for threshold in requested:
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Threshold must be finite and between 0 and 1.")

    ranked = sorted(zip(probabilities, targets), reverse=True)
    results = {}
    tp = fp = index = 0
    for threshold in sorted(set(requested), reverse=True):
        while index < len(ranked) and ranked[index][0] >= threshold:
            target = ranked[index][1]
            tp += int(target == 1)
            fp += int(target == 0)
            index += 1
        results[threshold] = BinaryMetrics(
            tp, baseline.false_positive - fp, fp,
            baseline.true_positive - tp,
        )
    return tuple((threshold, results[threshold]) for threshold in requested)


@dataclass(frozen=True)
class RocPoint:
    threshold: float
    false_positive_rate: float
    true_positive_rate: float


def roc_curve(targets: Sequence[int], probabilities: Sequence[float]) -> tuple[RocPoint, ...]:
    """Return ROC points in descending threshold order, grouping tied scores.

    The initial infinite threshold predicts no positives, even for scores of
    one. Both target classes are required for the rates to be defined.
    """
    baseline = binary_metrics(targets, probabilities, threshold=0)
    positives = baseline.true_positive
    negatives = baseline.false_positive
    if not positives or not negatives:
        raise ValueError("ROC analysis requires both target classes.")

    points = [RocPoint(math.inf, 0.0, 0.0)]
    thresholds = sorted(set(probabilities), reverse=True)
    for threshold, metrics in threshold_sweep(targets, probabilities, thresholds):
        points.append(RocPoint(threshold, metrics.false_positive / negatives,
                               metrics.true_positive / positives))
    return tuple(points)


def roc_auc(targets: Sequence[int], probabilities: Sequence[float]) -> float:
    """Integrate the ROC curve by trapezoids, giving tied scores half credit."""
    points = roc_curve(targets, probabilities)
    return math.fsum(
        (right.false_positive_rate - left.false_positive_rate)
        * (left.true_positive_rate + right.true_positive_rate) / 2
        for left, right in zip(points, points[1:])
    )


@dataclass(frozen=True)
class PrecisionRecallPoint:
    threshold: float
    precision: float
    recall: float


def precision_recall_curve(
    targets: Sequence[int], probabilities: Sequence[float],
) -> tuple[PrecisionRecallPoint, ...]:
    """Return points in descending threshold order, grouping tied scores.

    The initial (recall=0, precision=1) point is a plotting convention,
    not a measured precision. At least one positive target is required.
    """
    baseline = binary_metrics(targets, probabilities, threshold=0)
    positives = baseline.true_positive
    if not positives:
        raise ValueError("Precision-recall analysis requires positive targets.")

    points = [PrecisionRecallPoint(math.inf, 1.0, 0.0)]
    for threshold, metrics in threshold_sweep(
        targets, probabilities, sorted(set(probabilities), reverse=True)
    ):
        predicted = metrics.true_positive + metrics.false_positive
        points.append(PrecisionRecallPoint(
            threshold, metrics.true_positive / predicted,
            metrics.true_positive / positives,
        ))
    return tuple(points)


def average_precision(targets: Sequence[int], probabilities: Sequence[float]) -> float:
    """Weight precision by each increase in recall, without interpolation.

    Definition: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html
    """
    points = precision_recall_curve(targets, probabilities)
    return math.fsum(
        (right.recall - left.recall) * right.precision
        for left, right in zip(points, points[1:])
    )
