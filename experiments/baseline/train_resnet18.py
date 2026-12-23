"""Train the baseline ResNet-18 on CIFAR-100, driven by configs/default.yaml.

Run from the project root:

    # Full run (as configured; use a GPU, e.g. Google Colab)
    python experiments/baseline/train_resnet18.py

    # Continue an interrupted run (same command + --resume)
    python experiments/baseline/train_resnet18.py --resume

    # Quick smoke tests on a laptop CPU
    python experiments/baseline/train_resnet18.py --synthetic --epochs 2
    python experiments/baseline/train_resnet18.py --epochs 1 --max-batches 5

Outputs go to <paths.output_dir>/<run name>/: config.yaml, metrics.csv,
train.log and checkpoints/{last,best}.pt. The run name is
"<experiment.name>_seed<seed>", plus a suffix for every smoke-test option, so
smoke runs never mix with the real run.

Only the training (40k) and validation (5k) splits are used here: the best
checkpoint is chosen by validation accuracy only. The calibration split (5k)
and the CIFAR-100 test set are never used for training or checkpoint selection.
"""

from __future__ import annotations

import argparse
import logging
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader
from torchvision import datasets

from visiontrust.data import get_cifar100_dataloaders, get_eval_transform, get_train_transform, indices_fingerprint
from visiontrust.models import build_model
from visiontrust.training import build_optimizer, build_scheduler, fit
from visiontrust.utils import load_config, resolve_device, set_seed

logger = logging.getLogger("train_resnet18")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the baseline ResNet-18 on CIFAR-100.")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--resume", action="store_true", help="Continue from the run's checkpoints/last.pt.")
    parser.add_argument("--data-dir", type=str, help="Override paths.data_dir (machine-specific).")
    parser.add_argument("--output-dir", type=str, help="Override paths.output_dir (e.g. a Google Drive folder).")
    parser.add_argument("--seed", type=int, help="Override experiment.seed (weights and shuffling, not the data split).")
    parser.add_argument("--run-name", type=str, help="Override the automatic run folder name.")
    # Smoke-test options. They change the run, so they are recorded in the
    # saved config and added to the run name.
    parser.add_argument("--epochs", type=int, help="Override training.epochs (smoke tests).")
    parser.add_argument("--max-batches", type=int, help="Use only this many batches per epoch (smoke tests).")
    parser.add_argument("--synthetic", action="store_true", help="Use random images instead of CIFAR-100 (smoke tests).")
    return parser.parse_args()


def setup_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handlers = [logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, mode="a", encoding="utf-8")]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S", handlers=handlers)


def make_run_name(cfg: dict[str, Any], args: argparse.Namespace) -> str:
    name = f"{cfg['experiment']['name']}_seed{cfg['experiment']['seed']}"
    if args.epochs is not None:
        name += f"_ep{args.epochs}"
    if args.max_batches is not None:
        name += f"_mb{args.max_batches}"
    if args.synthetic:
        name += "_synthetic"
    return name


def git_commit() -> str:
    """Short hash of the checked-out commit, marked if there are uncommitted changes."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit}-dirty" if dirty else commit


def build_synthetic_loaders(batch_size: int, seed: int) -> tuple[DataLoader, DataLoader]:
    """Small random-image stand-ins for the CIFAR-100 loaders (no download needed)."""
    train_set = datasets.FakeData(
        size=512, image_size=(3, 32, 32), num_classes=100, transform=get_train_transform(), random_offset=0
    )
    val_set = datasets.FakeData(
        size=128, image_size=(3, 32, 32), num_classes=100, transform=get_eval_transform(), random_offset=512
    )
    train_loader = DataLoader(
        train_set, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed)
    )
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    # --- Apply command-line overrides (all recorded in the saved config) ---
    if args.data_dir:
        cfg["paths"]["data_dir"] = args.data_dir
    if args.output_dir:
        cfg["paths"]["output_dir"] = args.output_dir
    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs
    if args.seed is not None:
        cfg["experiment"]["seed"] = args.seed
    cfg["run"] = {"max_batches": args.max_batches, "synthetic": args.synthetic}

    if cfg["data"]["dataset"] != "cifar100":
        raise SystemExit(f"This script trains on CIFAR-100, but data.dataset is {cfg['data']['dataset']!r}.")

    seed = cfg["experiment"]["seed"]
    run_dir = Path(cfg["paths"]["output_dir"]) / (args.run_name or make_run_name(cfg, args))
    last_checkpoint = run_dir / "checkpoints" / "last.pt"

    # --- Never overwrite an existing run by accident ---
    if args.resume and not last_checkpoint.exists():
        raise SystemExit(f"--resume given, but no checkpoint found at {last_checkpoint}.")
    if not args.resume and last_checkpoint.exists():
        raise SystemExit(
            f"A run already exists in {run_dir}.\n"
            "Add --resume to continue it, or use --run-name to start a separate run."
        )

    setup_logging(run_dir / "train.log")
    set_seed(seed, deterministic=cfg["experiment"]["deterministic"])
    device = resolve_device(cfg["device"])

    gpu = f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""
    logger.info("Run directory: %s", run_dir.resolve())
    logger.info("Device: %s%s | torch %s | Python %s", device, gpu, torch.__version__, platform.python_version())
    logger.info("Seed: %d | deterministic: %s | git commit: %s", seed, cfg["experiment"]["deterministic"], git_commit())

    # --- Data: only the train and val loaders are used here. The calibration
    # split (temperature scaling, gate thresholds) and the test set are never
    # used for gradient updates or checkpoint selection. ---
    if args.synthetic:
        train_loader, val_loader = build_synthetic_loaders(cfg["data"]["batch_size"], seed)
    else:
        loaders = get_cifar100_dataloaders(
            data_dir=cfg["paths"]["data_dir"],
            batch_size=cfg["data"]["batch_size"],
            num_workers=cfg["data"]["num_workers"],
            validation_size=cfg["data"]["validation_size"],
            seed=seed,
            calibration_size=cfg["data"]["calibration_size"],
            calibration_seed=cfg["data"]["calibration_seed"],
            split_seed=cfg["data"]["split_seed"],
            device=device,
        )
        train_loader, val_loader = loaders.train, loaders.val
        # Recorded in the saved config (and checked on resume): later scripts
        # must use exactly these validation and calibration splits.
        cfg["run"]["val_split_sha256"] = indices_fingerprint(loaders.val.dataset.indices)
        cfg["run"]["calib_split_sha256"] = indices_fingerprint(loaders.calibration.dataset.indices)
        logger.info(
            "Split fingerprints: validation %s | calibration %s",
            cfg["run"]["val_split_sha256"], cfg["run"]["calib_split_sha256"],
        )
        logger.info(
            "Held out (not used in training): %d calibration images, %d test images",
            len(loaders.calibration.dataset), len(loaders.test.dataset),
        )
    logger.info(
        "Data: %s | %d train / %d val images | batch size %d",
        "synthetic" if args.synthetic else "CIFAR-100",
        len(train_loader.dataset), len(val_loader.dataset), cfg["data"]["batch_size"],
    )

    # --- Model, optimizer, scheduler (all from the config) ---
    model = build_model(**cfg["model"]).to(device)
    train_cfg = cfg["training"]
    optimizer = build_optimizer(
        model,
        name=train_cfg["optimizer"],
        learning_rate=train_cfg["learning_rate"],
        momentum=train_cfg["momentum"],
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = build_scheduler(optimizer, name=train_cfg["lr_scheduler"], epochs=train_cfg["epochs"])
    logger.info(
        "Model: %s (%d parameters) | %s lr=%s momentum=%s weight_decay=%s | %s schedule | %d epochs",
        cfg["model"]["architecture"], sum(p.numel() for p in model.parameters()),
        train_cfg["optimizer"], train_cfg["learning_rate"], train_cfg["momentum"], train_cfg["weight_decay"],
        train_cfg["lr_scheduler"], train_cfg["epochs"],
    )
    if args.max_batches is not None:
        logger.info("SMOKE TEST: only %d batches per epoch.", args.max_batches)

    if not args.resume:
        with (run_dir / "config.yaml").open("w", encoding="utf-8") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)

    # --- Train ---
    history = fit(
        model, train_loader, val_loader, optimizer, scheduler, device,
        epochs=train_cfg["epochs"], run_dir=run_dir, seed=seed, config=cfg,
        resume=args.resume, max_batches=args.max_batches,
    )

    if history:
        best = max(history, key=lambda row: row["val_acc"])
        logger.info("Done. Best validation accuracy %.2f%% at epoch %d.", 100 * best["val_acc"], best["epoch"])
    logger.info("Metrics:     %s", run_dir / "metrics.csv")
    logger.info("Checkpoints: %s", run_dir / "checkpoints")


# Required on Windows when num_workers > 0: DataLoader worker processes
# re-import this file, and must not start training themselves.
if __name__ == "__main__":
    main()
