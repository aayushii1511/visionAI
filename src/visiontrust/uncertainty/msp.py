"""Maximum Softmax Probability (MSP), the project's primary confidence score.

Softmax turns a row of logits into probabilities that add up to 1. MSP is the
largest of them (Hendrycks & Gimpel, 2017). Higher means more confident, not
necessarily more often correct: that gap is what calibration addresses.
"""

from __future__ import annotations

import torch


def softmax_probabilities(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Return ``softmax(logits / temperature)`` for logits of shape ``(N, classes)``.

    ``temperature`` above 1 makes probabilities less extreme, below 1 more
    extreme. It never changes which class is largest.

    Raises:
        ValueError: If the shape is wrong, a logit is not finite, or the
            temperature is not a positive finite number.
    """
    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] < 2:
        raise ValueError(f"logits must have shape (N, classes), got {tuple(logits.shape)}.")
    if not torch.isfinite(logits).all():
        raise ValueError("logits contain NaN or infinity.")
    if not 0 < temperature < float("inf"):
        raise ValueError(f"temperature must be positive and finite, got {temperature}.")
    return torch.softmax(logits.double() / temperature, dim=1)


def max_softmax_probability(
    logits: torch.Tensor, temperature: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(confidence, prediction)``, each of shape ``(N,)``."""
    confidence, prediction = softmax_probabilities(logits, temperature).max(dim=1)
    return confidence, prediction
