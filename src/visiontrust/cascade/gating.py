"""Single-threshold and window-based gating (after Xia & Bouganis, ICCV 2023).

Stage 1 is one model. Stage 2 adds a second model and averages the two sets of
softmax probabilities. The score at either stage is the maximum probability.

Both gates follow the same two steps:

1. Escalate the image if its stage-1 score s satisfies ``low <= s < high``.
2. Accept the final prediction if its final score is ``>= tau``, else abstain.
   The final score comes from stage 2 if escalated, otherwise from stage 1.

They differ only in ``low`` and ``high``: a single-threshold gate has ``low = 0``
(every unsure image is escalated); a window gate surrounds the accept/abstain
boundary, so very unsure images are not escalated.

Thresholds are fitted on the calibration split and then never changed.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Gate:
    kind: str  # "single" or "window"
    low: float
    high: float
    tau: float


@dataclass(frozen=True)
class CascadeOutput:
    escalated: torch.Tensor  # bool, (N,)
    accepted: torch.Tensor  # bool, (N,); False means abstain
    prediction: torch.Tensor  # class from the stage the image stopped at
    confidence: torch.Tensor  # score from the stage the image stopped at


def _check(probs1: torch.Tensor, probs2: torch.Tensor) -> None:
    if probs1.ndim != 2 or probs1.shape != probs2.shape or len(probs1) == 0:
        raise ValueError("Both probability tensors must have the same non-empty shape (N, classes).")
    for p in (probs1, probs2):
        if not ((p >= 0).all() and torch.allclose(p.sum(1), torch.ones_like(p.sum(1)), atol=1e-5)):
            raise ValueError("Rows must be probabilities that sum to 1 (did you pass logits?).")


def _route(probs1, probs2, low: float, high: float):
    """Decide who is escalated, and what each image's final score and class are."""
    score1, pred1 = probs1.max(dim=1)
    score2, pred2 = ((probs1 + probs2) / 2).max(dim=1)
    escalated = (score1 >= low) & (score1 < high)
    return escalated, torch.where(escalated, score2, score1), torch.where(escalated, pred2, pred1)


def fit_gate(
    kind: str, probs1: torch.Tensor, probs2: torch.Tensor, coverage: float = 0.8, escalation: float = 0.2
) -> Gate:
    """Choose thresholds from CALIBRATION-split probabilities.

    Args:
        kind: ``"single"`` or ``"window"``.
        coverage: Share of calibration images that should receive an answer.
        escalation: Share of calibration images that should be escalated, so
            that both kinds can be compared at the same compute cost.

    Raises:
        ValueError: On bad inputs, or if the window does not fit around the boundary.
    """
    _check(probs1, probs2)
    if not (0 < coverage <= 1 and 0 <= escalation <= 1):
        raise ValueError("coverage must be in (0, 1] and escalation in [0, 1].")
    score1 = probs1.double().max(dim=1).values

    def threshold(q: float) -> float:
        """Score below which a share q of calibration images falls."""
        if q <= 1e-12:
            return 0.0
        if q >= 1 - 1e-12:
            return float("inf")
        return torch.quantile(score1, q).item()

    if kind == "single":
        low, high = 0.0, threshold(escalation)
    elif kind == "window":
        # Centre the window on the stage-1 accept/abstain boundary.
        start, end = 1 - coverage - escalation / 2, 1 - coverage + escalation / 2
        if start < -1e-12 or end > 1 + 1e-12:
            raise ValueError(f"A window of {escalation} does not fit around coverage {coverage}.")
        low, high = threshold(start), threshold(end)
    else:
        raise ValueError(f"kind must be 'single' or 'window', got {kind!r}.")

    _, final_score, _ = _route(probs1.double(), probs2.double(), low, high)
    tau = 0.0 if coverage == 1 else torch.quantile(final_score, 1 - coverage).item()
    return Gate(kind, low, high, tau)


def apply_gate(gate: Gate, probs1: torch.Tensor, probs2: torch.Tensor) -> CascadeOutput:
    """Apply frozen thresholds. No labels are needed, and nothing is refitted."""
    _check(probs1, probs2)
    escalated, confidence, prediction = _route(probs1.double(), probs2.double(), gate.low, gate.high)
    return CascadeOutput(escalated, confidence >= gate.tau, prediction, confidence)


def summarize(output: CascadeOutput, labels: torch.Tensor) -> dict[str, float]:
    """Coverage, selective risk, escalation rate, abstention rate and cost."""
    if labels.shape != output.prediction.shape:
        raise ValueError("labels must have one entry per image.")
    answered = int(output.accepted.sum())
    wrong = int(((output.prediction != labels) & output.accepted).sum())
    escalation_rate = output.escalated.double().mean().item()
    return {
        "coverage": answered / len(labels),
        "abstention_rate": 1 - answered / len(labels),
        "selective_risk": wrong / answered if answered else float("nan"),
        "escalation_rate": escalation_rate,
        "models_per_image": 1 + escalation_rate,  # both stages cost the same
    }
