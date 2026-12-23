"""Calibration metrics: how well does confidence match accuracy?

Expected Calibration Error (ECE; Naeini et al., 2015; Guo et al., 2017):
group predictions into equal-width confidence bins, take the gap between
accuracy and mean confidence in each bin, and average the gaps, weighting each
bin by its share of the images. 0 is best.

Conventions (research/methodology.md section 7): top-label confidence only,
15 bins by default, each bin is (lower, upper], empty bins contribute nothing.
"""

from __future__ import annotations

from typing import NamedTuple

import torch


class CalibrationBin(NamedTuple):
    lower: float
    upper: float
    count: int
    mean_confidence: float  # NaN if the bin is empty
    accuracy: float  # NaN if the bin is empty


def calibration_bins(confidence: torch.Tensor, correct: torch.Tensor, num_bins: int = 15) -> list[CalibrationBin]:
    """Per-bin statistics (also the data behind a reliability diagram).

    Args:
        confidence: Top-label probability of each image, shape ``(N,)``, in [0, 1].
        correct: Whether each prediction was right, shape ``(N,)``, bool or 0/1.
        num_bins: Number of equal-width bins over [0, 1].

    Raises:
        ValueError: If the inputs are empty, mismatched or out of range.
    """
    if confidence.ndim != 1 or confidence.shape != correct.shape or len(confidence) == 0:
        raise ValueError("confidence and correct must be non-empty 1-D tensors of equal length.")
    if num_bins < 1:
        raise ValueError(f"num_bins must be positive, got {num_bins}.")
    confidence, correct = confidence.double().cpu(), correct.double().cpu()
    if not ((confidence >= 0) & (confidence <= 1)).all():
        raise ValueError("confidence must lie in [0, 1].")
    if not ((correct == 0) | (correct == 1)).all():
        raise ValueError("correct must contain only 0/1 or False/True.")

    edges = torch.arange(num_bins + 1, dtype=torch.float64) / num_bins
    # right=False puts a value equal to an edge into the lower bin: (lower, upper].
    index = torch.bucketize(confidence, edges[1:-1], right=False)

    bins = []
    for i in range(num_bins):
        inside = index == i
        count = int(inside.sum())
        bins.append(
            CalibrationBin(
                lower=edges[i].item(),
                upper=edges[i + 1].item(),
                count=count,
                mean_confidence=confidence[inside].mean().item() if count else float("nan"),
                accuracy=correct[inside].mean().item() if count else float("nan"),
            )
        )
    return bins


def expected_calibration_error(confidence: torch.Tensor, correct: torch.Tensor, num_bins: int = 15) -> float:
    """ECE as a fraction between 0 and 1 (multiply by 100 for percentage points)."""
    total = len(confidence)
    return sum(
        b.count / total * abs(b.accuracy - b.mean_confidence)
        for b in calibration_bins(confidence, correct, num_bins)
        if b.count
    )


def brier_score(probabilities: torch.Tensor, labels: torch.Tensor) -> float:
    """Multiclass Brier score (Brier, 1950). Lower is better.

    For each image: sum over ALL classes of (probability - target)^2, where the
    target is 1 for the true class and 0 elsewhere; then average over images.
    With this convention the range is 0 (certain and right) to 2 (certain and
    wrong). It is not divided by the number of classes.

    Args:
        probabilities: Shape ``(N, classes)``; each row sums to 1.
        labels: True class indices, shape ``(N,)``.

    Raises:
        ValueError: If shapes, probabilities or labels are invalid.
    """
    if probabilities.ndim != 2 or labels.ndim != 1 or len(labels) == 0 or len(probabilities) != len(labels):
        raise ValueError("Expected probabilities (N, classes) and labels (N,), with N > 0.")
    probabilities, labels = probabilities.double().cpu(), labels.long().cpu()
    sums = probabilities.sum(dim=1)
    if not ((probabilities >= 0).all() and torch.allclose(sums, torch.ones_like(sums), atol=1e-5)):
        raise ValueError("Each row must be non-negative and sum to 1 (did you pass logits?).")
    if not ((labels >= 0) & (labels < probabilities.shape[1])).all():
        raise ValueError("labels are out of range.")

    target = torch.zeros_like(probabilities)
    target[torch.arange(len(labels)), labels] = 1.0
    return ((probabilities - target) ** 2).sum(dim=1).mean().item()
