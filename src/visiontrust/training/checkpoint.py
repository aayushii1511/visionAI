"""Saving and loading training checkpoints, and checking that a resume is safe."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim.lr_scheduler import LRScheduler

CHECKPOINT_FORMAT_VERSION = 1

# Config entries that must be identical when resuming. Anything else (paths,
# num_workers, device) may legitimately differ, e.g. laptop vs. Colab.
RESUME_CRITICAL_KEYS = (
    "experiment.seed",
    "experiment.deterministic",
    "data.dataset",
    "data.split_seed",
    "data.validation_size",
    "data.calibration_size",
    "data.calibration_seed",
    "data.batch_size",
    "model",
    "training",
    "run",
)


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: LRScheduler,
    epoch: int,
    best_val_acc: float,
    best_epoch: int,
    seed: int,
    config: dict[str, Any],
    history: list[dict[str, float]],
) -> None:
    """Save everything needed to continue training after ``epoch`` has finished.

    The file is written to a temporary name first and then renamed, so an
    interruption during saving (e.g. a Colab disconnect) can never leave a
    half-written checkpoint in place of the previous good one.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "seed": seed,
        "config": config,
        "history": history,
        "rng_state": {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        },
        "torch_version": str(torch.__version__),  # plain str: loadable with weights_only=True
    }
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(state, tmp_path)
    os.replace(tmp_path, path)


def load_checkpoint(
    path: str | Path,
    model: nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: LRScheduler | None = None,
) -> dict[str, Any]:
    """Load a checkpoint and restore the given objects from it.

    The file is read onto the CPU first. ``load_state_dict`` then copies the
    weights into the model's existing parameters (on CPU or GPU), so a
    checkpoint saved on Colab's GPU can be loaded on a CPU-only laptop.
    ``weights_only=True`` means only tensors and plain Python data are
    unpickled, never arbitrary code.

    Returns:
        The full checkpoint dictionary (epoch, best_val_acc, config, history, ...).
    """
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if state.get("format_version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"Unsupported checkpoint format in {path}: {state.get('format_version')!r}.")
    if model is not None:
        model.load_state_dict(state["model_state"])
    if optimizer is not None:
        optimizer.load_state_dict(state["optimizer_state"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler_state"])
    return state


def restore_rng_state(rng_state: dict[str, Any]) -> None:
    """Restore PyTorch's random generators saved by :func:`save_checkpoint`.

    CUDA states are restored only when the same number of GPUs is available.
    """
    torch.set_rng_state(rng_state["torch"])
    cuda_states = rng_state.get("cuda", [])
    if cuda_states and torch.cuda.is_available() and len(cuda_states) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(cuda_states)


def _get(config: dict[str, Any], dotted_key: str) -> Any:
    value: Any = config
    for part in dotted_key.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def resume_config_mismatches(saved: dict[str, Any], current: dict[str, Any]) -> list[str]:
    """List the experiment settings that differ between a checkpoint and the current config.

    An empty list means it is safe to resume. Resuming with, say, a different
    learning rate would silently produce a run that matches neither setting.
    """
    mismatches = []
    for key in RESUME_CRITICAL_KEYS:
        saved_value, current_value = _get(saved, key), _get(current, key)
        if key == "data.split_seed":
            # Older checkpoints have no split_seed: the split used experiment.seed.
            saved_value = _get(saved, "experiment.seed") if saved_value is None else saved_value
            current_value = _get(current, "experiment.seed") if current_value is None else current_value
        if saved_value != current_value:
            mismatches.append(f"{key}: checkpoint has {saved_value!r}, current config has {current_value!r}")
    return mismatches
