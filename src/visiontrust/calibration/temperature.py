"""Temperature scaling (Guo et al., 2017).

One positive number T divides all logits before softmax. T is chosen to
minimise the negative log-likelihood (NLL) on held-out calibration data:

    NLL(T) = average of -log( softmax(logits / T)[true class] )

NLL is small when the true class gets a high probability, and very large when
the model is confidently wrong. The network's weights are never touched, and
the predicted class of every image stays the same.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch
from torch.nn import functional as F

# A fitted T outside this range means something is wrong (e.g. wrong labels).
T_MIN, T_MAX = 0.05, 20.0


class TemperatureFit(NamedTuple):
    temperature: float
    nll_before: float  # at T = 1
    nll_after: float  # at the fitted T
    num_samples: int


def negative_log_likelihood(logits: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0) -> float:
    """Mean NLL of ``softmax(logits / temperature)``. Lower is better."""
    return F.cross_entropy(logits.double() / temperature, labels).item()


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, max_iter: int = 100) -> TemperatureFit:
    """Find the temperature that minimises NLL on calibration-split logits.

    We optimise ``log T`` and use ``T = exp(log T)``, so T is positive by
    construction. L-BFGS is a standard optimiser for small smooth problems;
    float64 keeps the result stable.

    Args:
        logits: Shape ``(N, classes)``, from the CALIBRATION split only.
        labels: Integer class labels, shape ``(N,)``.
        max_iter: Maximum L-BFGS iterations.

    Raises:
        ValueError: If the inputs are malformed.
        RuntimeError: If no sensible minimum is found.
    """
    if logits.ndim != 2 or labels.ndim != 1 or len(logits) != len(labels) or len(labels) == 0:
        raise ValueError(f"Bad shapes: logits {tuple(logits.shape)}, labels {tuple(labels.shape)}.")
    if not torch.isfinite(logits).all():
        raise ValueError("logits contain NaN or infinity.")

    # clone(): logits made under torch.inference_mode() cannot be used by autograd.
    logits = logits.detach().cpu().double().clone()
    labels = labels.detach().cpu().long().clone()
    # With no mistakes, NLL keeps falling as T approaches 0: there is no best T.
    if (logits.argmax(dim=1) == labels).all():
        raise RuntimeError("Temperature fit failed: every prediction is correct, so no best T exists.")

    log_t = torch.zeros((), dtype=torch.float64, requires_grad=True)  # start at T = 1
    optimizer = torch.optim.LBFGS(
        [log_t], lr=1.0, max_iter=max_iter, tolerance_grad=1e-9,
        tolerance_change=1e-12, line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = F.cross_entropy(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    closure()  # recompute the gradient at the final point
    temperature = math.exp(log_t.item())
    gradient = abs(log_t.grad.item())

    if not (T_MIN < temperature < T_MAX) or not gradient < 1e-5:
        raise RuntimeError(f"Temperature fit failed: T={temperature:.4g}, gradient={gradient:.2g}.")

    return TemperatureFit(
        temperature=temperature,
        nll_before=negative_log_likelihood(logits, labels),
        nll_after=negative_log_likelihood(logits, labels, temperature),
        num_samples=len(labels),
    )
