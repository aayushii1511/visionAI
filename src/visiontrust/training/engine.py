"""One epoch of training and one epoch of evaluation."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.data import DataLoader

from visiontrust.training.metrics import EpochAccumulator, EpochResult


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    max_batches: int | None = None,
) -> EpochResult:
    """Train ``model`` for one pass over ``loader``.

    For every batch: move it to the device, compute logits and loss, clear
    the old gradients, backpropagate, and take an optimizer step.

    Args:
        max_batches: Stop after this many batches (for quick smoke tests only).
            ``None`` uses the whole loader.

    Raises:
        FloatingPointError: If the loss becomes NaN or infinite, so a diverged
            run stops immediately instead of training on garbage.
    """
    model.train()  # BatchNorm uses batch statistics and updates its running averages
    accumulator = EpochAccumulator()

    for batch_idx, (images, targets) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            raise FloatingPointError(f"Non-finite training loss ({loss_value}) at batch {batch_idx}.")

        loss.backward()
        optimizer.step()
        accumulator.update(loss_value, logits.detach(), targets)

    return accumulator.result()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    max_batches: int | None = None,
) -> EpochResult:
    """Compute average loss and accuracy of ``model`` on ``loader`` without training.

    Used for the validation set during training. Gradients are disabled and
    the model is in eval mode (BatchNorm uses its stored running statistics),
    so the weights are not changed.
    """
    model.eval()
    accumulator = EpochAccumulator()

    for batch_idx, (images, targets) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, targets)
        accumulator.update(loss.item(), logits, targets)

    return accumulator.result()
