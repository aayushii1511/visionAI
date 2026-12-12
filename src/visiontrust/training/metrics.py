"""Loss and accuracy bookkeeping over one epoch."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class EpochResult:
    """Average loss and accuracy over all samples seen in one epoch."""

    loss: float
    accuracy: float  # fraction in [0, 1], not a percentage
    num_samples: int


def count_correct(logits: torch.Tensor, targets: torch.Tensor) -> int:
    """Number of samples whose highest logit is the true class (top-1)."""
    return int((logits.argmax(dim=1) == targets).sum().item())


class EpochAccumulator:
    """Accumulates per-batch results into per-sample epoch averages.

    ``CrossEntropyLoss`` returns the *mean* loss of a batch. The last batch of
    an epoch is usually smaller, so simply averaging batch means would give it
    too much weight. Instead we multiply each batch mean by its batch size,
    sum, and divide by the total number of samples.
    """

    def __init__(self) -> None:
        self.total_loss = 0.0
        self.correct = 0
        self.num_samples = 0

    def update(self, batch_mean_loss: float, logits: torch.Tensor, targets: torch.Tensor) -> None:
        batch_size = targets.size(0)
        self.total_loss += batch_mean_loss * batch_size
        self.correct += count_correct(logits, targets)
        self.num_samples += batch_size

    def result(self) -> EpochResult:
        if self.num_samples == 0:
            raise ValueError("No samples were processed in this epoch.")
        return EpochResult(
            loss=self.total_loss / self.num_samples,
            accuracy=self.correct / self.num_samples,
            num_samples=self.num_samples,
        )
