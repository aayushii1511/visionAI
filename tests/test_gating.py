"""Gating tests on ten hand-made images."""

from __future__ import annotations

import pytest
import torch

from visiontrust.cascade import Gate, apply_gate, fit_gate, summarize


def two_class(scores, winner=0):
    p = torch.tensor(scores, dtype=torch.float64)
    probs = torch.stack([p, 1 - p], dim=1)
    return probs if winner == 0 else probs.flip(1)


STAGE1 = two_class([0.51, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95])
STAGE2 = two_class([0.99] * 10)


def test_window_escalates_only_scores_inside_the_window():
    out = apply_gate(Gate("window", low=0.6, high=0.75, tau=0.7), STAGE1, STAGE2)
    # 0.60, 0.65, 0.70 are inside [0.6, 0.75); the boundary 0.75 is not.
    assert out.escalated.tolist() == [False, False, True, True, True, False, False, False, False, False]
    # 0.51 and 0.55 abstain without a second opinion; escalated ones use the average.
    assert out.accepted.tolist() == [False, False] + [True] * 8
    assert out.confidence[2].item() == pytest.approx((0.60 + 0.99) / 2)


def test_single_threshold_escalates_everything_below():
    out = apply_gate(Gate("single", low=0.0, high=0.65, tau=0.7), STAGE1, STAGE2)
    assert out.escalated.tolist() == [True] * 3 + [False] * 7


def test_summary_hand_calculation():
    out = apply_gate(Gate("window", 0.6, 0.75, 0.7), STAGE1, STAGE2)
    labels = torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])  # two answered images are wrong
    result = summarize(out, labels)
    assert result["coverage"] == pytest.approx(0.8)
    assert result["selective_risk"] == pytest.approx(2 / 8)
    assert result["escalation_rate"] == pytest.approx(0.3)
    assert result["models_per_image"] == pytest.approx(1.3)


@pytest.mark.parametrize("kind", ["single", "window"])
def test_fitted_gates_hit_the_same_coverage_and_cost(kind):
    generator = torch.Generator().manual_seed(0)
    p1 = torch.softmax(torch.randn(1000, 10, generator=generator) * 3, dim=1)
    p2 = torch.softmax(torch.randn(1000, 10, generator=generator) * 3, dim=1)
    gate = fit_gate(kind, p1, p2, coverage=0.8, escalation=0.2)
    result = summarize(apply_gate(gate, p1, p2), torch.zeros(1000, dtype=torch.long))
    assert result["coverage"] == pytest.approx(0.8, abs=0.002)
    assert result["escalation_rate"] == pytest.approx(0.2, abs=0.002)


def test_no_escalation_and_full_escalation_references():
    never = apply_gate(fit_gate("single", STAGE1, STAGE2, escalation=0.0), STAGE1, STAGE2)
    always = apply_gate(fit_gate("single", STAGE1, STAGE2, escalation=1.0), STAGE1, STAGE2)
    assert not never.escalated.any() and always.escalated.all()


def test_bad_inputs_rejected():
    with pytest.raises(ValueError):
        fit_gate("window", STAGE1, STAGE2, coverage=0.95, escalation=0.2)
    with pytest.raises(ValueError):
        fit_gate("other", STAGE1, STAGE2)
    with pytest.raises(ValueError):
        apply_gate(Gate("single", 0, 0.5, 0.5), torch.randn(3, 2), torch.randn(3, 2))
