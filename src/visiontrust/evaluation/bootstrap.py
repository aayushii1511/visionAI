"""Selective risk at matched coverage, with paired bootstrap intervals."""

from __future__ import annotations

import torch


def risk_at_coverage(confidence: torch.Tensor, correct: torch.Tensor, coverage: float) -> float:
    """Error rate among the ``coverage`` share of images with the highest confidence."""
    if confidence.ndim != 1 or confidence.shape != correct.shape:
        raise ValueError("confidence and correct must be 1-D tensors of equal length.")
    answered = round(coverage * len(confidence))
    if not 1 <= answered <= len(confidence):
        raise ValueError("coverage must select at least one image and at most all of them.")
    chosen = confidence.argsort(descending=True, stable=True)[:answered]
    return 1 - correct[chosen].double().mean().item()


def paired_bootstrap_difference(
    first: tuple[torch.Tensor, torch.Tensor],
    second: tuple[torch.Tensor, torch.Tensor],
    coverage: float = 0.8,
    num_resamples: int = 10_000,
    seed: int = 2026,
) -> dict[str, float]:
    """Risk of ``first`` minus risk of ``second``, each given as (confidence, correct).

    Each resample draws images with replacement and uses the SAME images for
    both methods, so that "this set happened to be easy" cancels out.

    Returns:
        The difference on the real data and a 95% percentile interval.
        A negative difference means ``first`` makes fewer errors.
    """
    n = len(first[0])
    if len(second[0]) != n:
        raise ValueError("Both methods must be evaluated on the same images.")
    generator = torch.Generator().manual_seed(seed)
    differences = torch.empty(num_resamples, dtype=torch.float64)
    for i in range(num_resamples):
        rows = torch.randint(n, (n,), generator=generator)
        differences[i] = risk_at_coverage(first[0][rows], first[1][rows], coverage) - risk_at_coverage(
            second[0][rows], second[1][rows], coverage
        )
    low, high = torch.quantile(differences, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    point = risk_at_coverage(*first, coverage) - risk_at_coverage(*second, coverage)
    return {"difference": point, "ci95_low": low, "ci95_high": high}


def paired_bootstrap_mean_difference(
    first: tuple[torch.Tensor, torch.Tensor],
    second: tuple[torch.Tensor, torch.Tensor],
    coverage: float = 0.8,
    num_resamples: int = 1000,
    seed: int = 2026,
) -> dict[str, float]:
    """Like :func:`paired_bootstrap_difference`, averaged over several conditions.

    Each tensor has shape (conditions, images), and image i is the same picture
    in every condition. One resample of images is therefore used for all
    conditions and both methods.
    """
    if first[0].ndim != 2 or first[0].shape != second[0].shape:
        raise ValueError("Expected two (conditions, images) pairs of equal shape.")
    n = first[0].shape[1]
    answered = round(coverage * n)
    if not 1 <= answered <= n:
        raise ValueError("coverage must select at least one image and at most all of them.")

    def mean_risk(method, rows):
        confidence, correct = method[0][:, rows], method[1][:, rows]
        chosen = confidence.topk(answered, dim=1).indices
        return 1 - correct.gather(1, chosen).double().mean().item()

    generator = torch.Generator().manual_seed(seed)
    differences = torch.empty(num_resamples, dtype=torch.float64)
    for i in range(num_resamples):
        rows = torch.randint(n, (n,), generator=generator)
        differences[i] = mean_risk(first, rows) - mean_risk(second, rows)
    low, high = torch.quantile(differences, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    everything = torch.arange(n)
    point = mean_risk(first, everything) - mean_risk(second, everything)
    return {"difference": point, "ci95_low": low, "ci95_high": high}
