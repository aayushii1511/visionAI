"""The full training loop: epochs, best-model selection, checkpoints, CSV metrics.

Only the training and validation loaders are passed in. The calibration split
and the test set never reach this module, so they cannot influence gradient
updates or checkpoint selection.

Files written into ``run_dir``::

    metrics.csv              one row per finished epoch
    checkpoints/last.pt      state after the most recent epoch (used to resume)
    checkpoints/best.pt      state after the epoch with the highest validation accuracy
"""

from __future__ import annotations

import csv
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from visiontrust.training.checkpoint import (
    load_checkpoint,
    restore_rng_state,
    resume_config_mismatches,
    save_checkpoint,
)
from visiontrust.training.engine import evaluate, train_one_epoch

logger = logging.getLogger(__name__)

CSV_COLUMNS = ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time_sec"]
METRICS_FILENAME = "metrics.csv"
LAST_CHECKPOINT = "last.pt"
BEST_CHECKPOINT = "best.pt"


def write_metrics_csv(path: str | Path, history: list[dict[str, float]]) -> None:
    """(Re)write the full metrics CSV from ``history``.

    The whole file is rewritten every epoch from the history stored in the
    checkpoint, so after a resume the CSV always matches the checkpoint
    exactly (no duplicated or missing rows). If the file is locked, e.g.
    open in Excel on Windows, a warning is logged and training continues.
    The next epoch rewrites it.
    """
    path = Path(path)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(history)
    try:
        os.replace(tmp_path, path)
    except PermissionError:
        logger.warning("Could not update %s (is it open in another program?). Will retry next epoch.", path)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: LRScheduler,
    device: torch.device,
    epochs: int,
    run_dir: str | Path,
    seed: int,
    config: dict[str, Any],
    resume: bool = False,
    max_batches: int | None = None,
) -> list[dict[str, float]]:
    """Train for ``epochs`` epochs, validating and checkpointing after each one.

    The model must already be on ``device``, and ``optimizer``/``scheduler``
    must have been built for it.

    Args:
        epochs: Total number of epochs of the run (also when resuming).
        run_dir: Folder for metrics and checkpoints of this run.
        seed: The experiment seed. Each epoch's shuffle order is derived from
            ``seed + epoch``, so a resumed run sees the same batch order.
        config: The experiment configuration; stored in every checkpoint and
            compared against the checkpoint's copy when resuming.
        resume: Continue from ``run_dir/checkpoints/last.pt``.
        max_batches: Limit batches per epoch (smoke tests only).

    Returns:
        The metrics history: one dict per finished epoch, keys = ``CSV_COLUMNS``.
    """
    run_dir = Path(run_dir)
    checkpoint_dir = run_dir / "checkpoints"
    last_path = checkpoint_dir / LAST_CHECKPOINT
    best_path = checkpoint_dir / BEST_CHECKPOINT
    metrics_path = run_dir / METRICS_FILENAME
    run_dir.mkdir(parents=True, exist_ok=True)

    criterion = nn.CrossEntropyLoss()
    start_epoch, best_val_acc, best_epoch = 1, -1.0, 0
    history: list[dict[str, float]] = []

    if resume:
        state = load_checkpoint(last_path, model, optimizer, scheduler)
        mismatches = resume_config_mismatches(state["config"], config)
        if mismatches:
            raise ValueError("Cannot resume: the config differs from the checkpoint:\n  " + "\n  ".join(mismatches))
        restore_rng_state(state["rng_state"])
        start_epoch = state["epoch"] + 1
        best_val_acc, best_epoch = state["best_val_acc"], state["best_epoch"]
        history = state["history"]
        write_metrics_csv(metrics_path, history)
        logger.info(
            "Resumed from %s after epoch %d (best val acc %.4f at epoch %d).",
            last_path, state["epoch"], best_val_acc, best_epoch,
        )
        if start_epoch > epochs:
            logger.info("All %d epochs are already complete. Nothing to do.", epochs)

    for epoch in range(start_epoch, epochs + 1):
        # Make the shuffle order a function of (seed, epoch) only, so it is the
        # same whether or not the run was interrupted and resumed.
        if getattr(train_loader, "generator", None) is not None:
            train_loader.generator.manual_seed(seed + epoch)

        lr = optimizer.param_groups[0]["lr"]  # the learning rate used during this epoch
        start_time = time.perf_counter()

        train_result = train_one_epoch(model, train_loader, criterion, optimizer, device, max_batches)
        val_result = evaluate(model, val_loader, criterion, device, max_batches)
        scheduler.step()

        epoch_time = time.perf_counter() - start_time
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_result.loss,
                "train_acc": train_result.accuracy,
                "val_loss": val_result.loss,
                "val_acc": val_result.accuracy,
                "lr": lr,
                "epoch_time_sec": round(epoch_time, 2),
            }
        )

        is_best = val_result.accuracy > best_val_acc
        if is_best:
            best_val_acc, best_epoch = val_result.accuracy, epoch

        save_checkpoint(
            last_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            best_val_acc=best_val_acc,
            best_epoch=best_epoch,
            seed=seed,
            config=config,
            history=history,
        )
        if is_best:
            # Copy, then rename: an interruption mid-copy cannot corrupt best.pt.
            best_tmp = best_path.with_name(best_path.name + ".tmp")
            shutil.copyfile(last_path, best_tmp)
            os.replace(best_tmp, best_path)
        write_metrics_csv(metrics_path, history)

        logger.info(
            "Epoch %3d/%d | train loss %.4f acc %6.2f%% | val loss %.4f acc %6.2f%% | lr %.5f | %6.1fs%s",
            epoch, epochs,
            train_result.loss, 100 * train_result.accuracy,
            val_result.loss, 100 * val_result.accuracy,
            lr, epoch_time,
            "  <- best" if is_best else "",
        )

    return history
