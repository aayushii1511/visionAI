"""ECE and Brier score tests with answers worked out by hand."""

from __future__ import annotations

import pytest
import torch

from visiontrust.evaluation.calibration_metrics import brier_score, calibration_bins, expected_calibration_error


def test_ece_hand_calculation():
    # 6 images at 0.9 with 4 right: gap 0.2333. 4 images at 0.5 with 3 right: gap 0.25.
    # ECE = 0.6 * 0.2333 + 0.4 * 0.25 = 0.24
    confidence = torch.tensor([0.9] * 6 + [0.5] * 4)
    correct = torch.tensor([1, 1, 1, 1, 0, 0, 1, 1, 1, 0])
    assert expected_calibration_error(confidence, correct) == pytest.approx(0.24, abs=1e-6)


def test_opposite_errors_do_not_cancel():
    # Average confidence and accuracy are both 0.6, but each bin is off by 0.1.
    confidence = torch.tensor([0.9] * 5 + [0.3] * 5)
    correct = torch.tensor([1, 1, 1, 1, 0, 1, 1, 0, 0, 0])
    assert expected_calibration_error(confidence, correct) == pytest.approx(0.10, abs=1e-6)


def test_perfect_calibration_is_zero():
    assert expected_calibration_error(torch.tensor([0.75] * 4), torch.tensor([1, 1, 1, 0])) == pytest.approx(0.0)


def test_boundary_values_go_to_the_lower_bin():
    bins = calibration_bins(torch.tensor([0.0, 0.5, 1.0], dtype=torch.float64), torch.tensor([0, 1, 1]), num_bins=2)
    assert [b.count for b in bins] == [2, 1]


@pytest.mark.parametrize(
    "confidence, correct",
    [([], []), ([0.5], [1, 0]), ([1.2], [1]), ([float("nan")], [1]), ([0.5], [2])],
)
def test_bad_inputs_rejected(confidence, correct):
    with pytest.raises(ValueError):
        expected_calibration_error(torch.tensor(confidence), torch.tensor(correct))


def test_brier_hand_calculation():
    # Image 1: (0.7-1)^2 + 0.2^2 + 0.1^2 = 0.14
    # Image 2: 0.7^2 + (0.2-1)^2 + 0.1^2 = 1.14    mean = 0.64
    probabilities = torch.tensor([[0.7, 0.2, 0.1], [0.7, 0.2, 0.1]])
    assert brier_score(probabilities, torch.tensor([0, 1])) == pytest.approx(0.64, abs=1e-6)


def test_brier_best_and_worst_values():
    certain = torch.tensor([[1.0, 0.0]])
    assert brier_score(certain, torch.tensor([0])) == 0.0
    assert brier_score(certain, torch.tensor([1])) == 2.0


@pytest.mark.parametrize(
    "probabilities, labels",
    [([[2.0, -1.0]], [0]), ([[0.5, 0.4]], [0]), ([[0.5, 0.5]], [2]), ([[0.5, 0.5]], [0, 1])],
)
def test_brier_rejects_bad_inputs(probabilities, labels):
    with pytest.raises(ValueError):
        brier_score(torch.tensor(probabilities), torch.tensor(labels))
