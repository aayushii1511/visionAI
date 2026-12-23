"""Tests for MSP and temperature scaling, with hand-checkable numbers."""

from __future__ import annotations

import math

import pytest
import torch

from visiontrust.calibration.temperature import fit_temperature, negative_log_likelihood
from visiontrust.uncertainty.msp import max_softmax_probability, softmax_probabilities


def three_of_four_correct(logit_gap: float):
    """Four identical 2-class predictions of class 0; exactly three are right."""
    logits = torch.tensor([[logit_gap, 0.0]] * 4)
    labels = torch.tensor([0, 0, 0, 1])
    return logits, labels


def test_msp_hand_checked():
    # softmax([ln 3, 0]) = [3/4, 1/4]
    confidence, prediction = max_softmax_probability(torch.tensor([[math.log(3), 0.0], [0.0, 0.0]]))
    assert confidence.tolist() == pytest.approx([0.75, 0.5])
    assert prediction[0] == 0


def test_temperature_softens_without_changing_predictions():
    logits = torch.randn(50, 10, generator=torch.Generator().manual_seed(0)) * 5
    conf_1, pred_1 = max_softmax_probability(logits, 1.0)
    conf_3, pred_3 = max_softmax_probability(logits, 3.0)
    assert torch.equal(pred_1, pred_3)
    assert (conf_3 < conf_1).all()
    torch.testing.assert_close(softmax_probabilities(logits, 3.0).sum(1), torch.ones(50, dtype=torch.float64))


@pytest.mark.parametrize("true_t", [0.5, 1.0, 2.0])
def test_fit_recovers_known_temperature(true_t):
    # Best NLL when confidence equals accuracy (0.75): gap / T = ln 3.
    logits, labels = three_of_four_correct(true_t * math.log(3))
    fit = fit_temperature(logits, labels)
    assert fit.temperature == pytest.approx(true_t, rel=1e-4)
    assert fit.nll_after <= fit.nll_before + 1e-12


def test_fit_beats_neighbouring_temperatures_and_accepts_inference_tensors():
    generator = torch.Generator().manual_seed(1)
    with torch.inference_mode():  # this is how collect_logits produces them
        logits = torch.randn(500, 10, generator=generator) * 4
    labels = torch.where(torch.rand(500, generator=generator) < 0.6, logits.argmax(1), 0)
    fit = fit_temperature(logits, labels)
    for factor in (0.98, 1.02):
        assert fit.nll_after < negative_log_likelihood(logits, labels, fit.temperature * factor)


def test_fit_rejects_degenerate_data():
    # Every prediction correct: the "best" T goes towards zero.
    with pytest.raises(RuntimeError):
        fit_temperature(torch.tensor([[2.0, 0.0]] * 4), torch.tensor([0, 0, 0, 0]))


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("inf"), float("nan")])
def test_invalid_temperature_rejected(temperature):
    with pytest.raises(ValueError):
        softmax_probabilities(torch.zeros(2, 3), temperature)
