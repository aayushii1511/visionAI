"""Optimizer and learning-rate scheduler built from the ``training`` config section.

Only the options named in ``configs/default.yaml`` are supported. Any other
name raises an error instead of being silently replaced by something else.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler


def build_optimizer(
    model: nn.Module,
    name: str,
    learning_rate: float,
    momentum: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """Create the optimizer (``training.optimizer``; only ``"sgd"`` so far).

    SGD with momentum; weight decay (L2 regularisation) is applied to all
    parameters. Nesterov momentum is not used because the config does not ask for it.
    """
    if name.lower() != "sgd":
        raise ValueError(f"Unsupported optimizer {name!r}. Available: 'sgd'.")
    return torch.optim.SGD(
        model.parameters(),
        lr=float(learning_rate),
        momentum=float(momentum),
        weight_decay=float(weight_decay),
    )


def build_scheduler(optimizer: torch.optim.Optimizer, name: str, epochs: int) -> LRScheduler:
    """Create the learning-rate scheduler (``training.lr_scheduler``; only ``"cosine"`` so far).

    Cosine annealing over ``epochs`` epochs, stepped once per epoch: the
    learning rate in epoch ``e`` (1-based) is
    ``lr0 * (1 + cos(pi * (e - 1) / epochs)) / 2``, falling smoothly from
    ``lr0`` towards 0. There is no warm-up phase.
    """
    if name.lower() != "cosine":
        raise ValueError(f"Unsupported lr_scheduler {name!r}. Available: 'cosine'.")
    return CosineAnnealingLR(optimizer, T_max=epochs)
