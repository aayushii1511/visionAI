"""AUROC and risk-coverage tests with answers worked out by hand."""

from __future__ import annotations

import pytest
import torch

from visiontrust.evaluation.selective_metrics import (
    area_under_risk_coverage,
    error_detection_auroc,
    risk_coverage_curve,
)

# The only error is the third most confident of four images.
CONFIDENCE = torch.tensor([0.9, 0.8, 0.7, 0.6])
CORRECT = torch.tensor([1, 1, 0, 1])


def test_hand_calculation():
    coverage, risk = risk_coverage_curve(CONFIDENCE, CORRECT)
    assert coverage.tolist() == pytest.approx([0.25, 0.5, 0.75, 1.0])
    assert risk.tolist() == pytest.approx([0, 0, 1 / 3, 1 / 4])
    assert area_under_risk_coverage(CONFIDENCE, CORRECT) == pytest.approx((1 / 3 + 1 / 4) / 4)
    # The wrong image is less confident than 2 of the 3 right ones.
    assert error_detection_auroc(CONFIDENCE, CORRECT) == pytest.approx(2 / 3)


def test_input_order_does_not_matter():
    order = torch.tensor([2, 0, 3, 1])
    assert area_under_risk_coverage(CONFIDENCE[order], CORRECT[order]) == pytest.approx(
        area_under_risk_coverage(CONFIDENCE, CORRECT)
    )


def test_all_tied_confidence_is_pure_guessing():
    confidence, correct = torch.full((4,), 0.5), torch.tensor([0, 1, 1, 1])
    assert error_detection_auroc(confidence, correct) == pytest.approx(0.5)
    assert risk_coverage_curve(confidence, correct)[1].tolist() == pytest.approx([0.25] * 4)


def test_auroc_matches_scikit_learn_with_ties():
    metrics = pytest.importorskip("sklearn.metrics")
    generator = torch.Generator().manual_seed(0)
    confidence = torch.randint(0, 20, (500,), generator=generator) / 20
    correct = torch.rand(500, generator=generator) < confidence
    expected = metrics.roc_auc_score((~correct).numpy(), (-confidence).numpy())
    assert error_detection_auroc(confidence, correct) == pytest.approx(expected)


def test_auroc_needs_both_outcomes():
    with pytest.raises(ValueError):
        error_detection_auroc(CONFIDENCE, torch.ones(4))


def test_empty_input_rejected():
    with pytest.raises(ValueError):
        risk_coverage_curve(torch.tensor([]), torch.tensor([]))
