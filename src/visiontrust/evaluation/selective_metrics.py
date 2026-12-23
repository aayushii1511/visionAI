"""Can the confidence score tell right answers from wrong ones?

- Error-detection AUROC: pick one wrong and one right prediction at random. It
  is the chance that the wrong one has the LOWER confidence (ties count half).
  1.0 is perfect, 0.5 is guessing.
- Risk-coverage curve: answer only the most confident images first. Coverage is
  the share answered; risk is the error rate among those answered.
- AURC: the average risk over coverages 1/N, 2/N, ..., 1. Lower is better.

Conventions (research/methodology.md section 7): for AUROC the positive class
is "incorrect". Images with equal confidence are indistinguishable, so their
errors are spread evenly across them (the expected value over random ordering).
"""

from __future__ import annotations

import torch


def _validate(confidence: torch.Tensor, correct: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if confidence.ndim != 1 or confidence.shape != correct.shape or len(confidence) == 0:
        raise ValueError("confidence and correct must be non-empty 1-D tensors of equal length.")
    confidence, correct = confidence.double().cpu(), correct.double().cpu()
    if not torch.isfinite(confidence).all():
        raise ValueError("confidence contains NaN or infinity.")
    if not ((correct == 0) | (correct == 1)).all():
        raise ValueError("correct must contain only 0/1 or False/True.")
    return confidence, correct


def error_detection_auroc(confidence: torch.Tensor, correct: torch.Tensor) -> float:
    """AUROC for detecting incorrect predictions from low confidence.

    Raises:
        ValueError: If inputs are invalid, or all predictions are right or all wrong.
    """
    confidence, correct = _validate(confidence, correct)
    wrong = correct == 0
    num_wrong = int(wrong.sum())
    num_right = len(correct) - num_wrong
    if num_wrong == 0 or num_right == 0:
        raise ValueError("AUROC needs at least one correct and one incorrect prediction.")

    # Mann-Whitney U statistic on uncertainty = -confidence, using average ranks for ties.
    _, group, counts = torch.unique(-confidence, sorted=True, return_inverse=True, return_counts=True)
    average_rank = counts.cumsum(0).double() - (counts.double() - 1) / 2
    rank_sum = average_rank[group][wrong].sum().item()
    return (rank_sum - num_wrong * (num_wrong + 1) / 2) / (num_wrong * num_right)


def risk_coverage_curve(confidence: torch.Tensor, correct: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(coverage, risk)``, each of length N, answering the most confident first."""
    confidence, correct = _validate(confidence, correct)
    _, group, counts = torch.unique(-confidence, sorted=True, return_inverse=True, return_counts=True)
    group_errors = torch.zeros(len(counts), dtype=torch.float64).index_add_(0, group, 1 - correct)
    # One entry per image in confidence order, holding its tie group's error rate.
    expected_errors = (group_errors / counts).repeat_interleave(counts)

    answered = torch.arange(1, len(correct) + 1, dtype=torch.float64)
    return answered / len(correct), expected_errors.cumsum(0) / answered


def area_under_risk_coverage(confidence: torch.Tensor, correct: torch.Tensor) -> float:
    """AURC: mean selective risk over all N coverage levels."""
    return risk_coverage_curve(confidence, correct)[1].mean().item()
