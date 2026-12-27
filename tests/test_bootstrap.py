"""Matched-coverage risk and bootstrap tests."""

from __future__ import annotations

import pytest
import torch

from visiontrust.evaluation.bootstrap import (
    paired_bootstrap_difference,
    paired_bootstrap_mean_difference,
    risk_at_coverage,
)


def test_risk_at_coverage_hand_calculation():
    confidence = torch.tensor([0.9, 0.2, 0.8, 0.7, 0.6])
    correct = torch.tensor([True, False, False, True, True])
    # 80% coverage answers the four most confident; one of them is wrong.
    assert risk_at_coverage(confidence, correct, 0.8) == pytest.approx(0.25)


def test_identical_methods_have_zero_difference():
    method = (torch.linspace(0, 1, 50), torch.arange(50) % 3 > 0)
    result = paired_bootstrap_difference(method, method, num_resamples=200)
    assert result == {"difference": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}


def test_clearly_better_method_has_interval_below_zero():
    confidence = torch.rand(500, generator=torch.Generator().manual_seed(1))
    good = (confidence, torch.ones(500, dtype=torch.bool))
    bad = (confidence, torch.arange(500) % 2 == 0)
    assert paired_bootstrap_difference(good, bad, num_resamples=200)["ci95_high"] < 0


def test_bad_inputs_rejected():
    with pytest.raises(ValueError):
        risk_at_coverage(torch.rand(3), torch.ones(3, dtype=torch.bool), 0.0)
    with pytest.raises(ValueError):
        paired_bootstrap_difference((torch.rand(3), torch.ones(3)), (torch.rand(4), torch.ones(4)))


def test_mean_difference_averages_the_conditions():
    generator = torch.Generator().manual_seed(3)
    a = (torch.rand(2, 100, generator=generator), torch.rand(2, 100, generator=generator) < 0.7)
    b = (torch.rand(2, 100, generator=generator), torch.rand(2, 100, generator=generator) < 0.6)
    expected = sum(risk_at_coverage(a[0][i], a[1][i], 0.8) - risk_at_coverage(b[0][i], b[1][i], 0.8) for i in (0, 1)) / 2
    result = paired_bootstrap_mean_difference(a, b, num_resamples=100)
    assert result["difference"] == pytest.approx(expected)
    assert result["ci95_low"] <= result["ci95_high"]
