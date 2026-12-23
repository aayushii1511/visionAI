"""Smoke test: build the CIFAR-100 DataLoaders from the config and inspect one batch.

Run from the project root:

    python experiments/baseline/inspect_cifar100_data.py
    python experiments/baseline/inspect_cifar100_data.py --config configs/default.yaml

On the first run this downloads CIFAR-100 (about 160 MB) into ``paths.data_dir``.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import torch
import yaml

from visiontrust.data import CIFAR100_MEAN, CIFAR100_STD, get_cifar100_dataloaders, indices_fingerprint
from visiontrust.utils import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    with args.config.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if cfg["data"]["dataset"] != "cifar100":
        raise SystemExit(f"This script expects data.dataset = cifar100, got {cfg['data']['dataset']!r}.")

    device = resolve_device(cfg["device"])
    print(f"Device: {device}  (torch {torch.__version__}, CUDA available: {torch.cuda.is_available()})")

    loaders = get_cifar100_dataloaders(
        data_dir=cfg["paths"]["data_dir"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        validation_size=cfg["data"]["validation_size"],
        seed=cfg["experiment"]["seed"],
        calibration_size=cfg["data"]["calibration_size"],
        calibration_seed=cfg["data"]["calibration_seed"],
        split_seed=cfg["data"]["split_seed"],
        device=device,
    )
    train_loader = loaders.train

    for name, loader in loaders._asdict().items():
        print(f"{name:>11}: {len(loader.dataset):>6} images, {len(loader):>4} batches")
    print(f"validation fingerprint:  {indices_fingerprint(loaders.val.dataset.indices)}")
    print(f"calibration fingerprint: {indices_fingerprint(loaders.calibration.dataset.indices)}")

    start = time.perf_counter()
    images, labels = next(iter(train_loader))
    print(f"\nFirst training batch loaded in {time.perf_counter() - start:.2f} s")
    images, labels = images.to(device), labels.to(device)

    print(f"images: shape={tuple(images.shape)}, dtype={images.dtype}, device={images.device}")
    print(f"labels: shape={tuple(labels.shape)}, dtype={labels.dtype}, range=[{labels.min()}, {labels.max()}]")
    print(f"first 10 labels: {labels[:10].tolist()}")

    # After normalisation each channel should have mean ~0 and std ~1.
    print(f"per-channel mean: {[round(x, 3) for x in images.mean(dim=(0, 2, 3)).tolist()]}  (expect ~0)")
    print(f"per-channel std:  {[round(x, 3) for x in images.std(dim=(0, 2, 3)).tolist()]}  (expect ~1)")
    print(f"normalisation constants: mean={CIFAR100_MEAN}, std={CIFAR100_STD}")

    class_names = train_loader.dataset.dataset.classes
    print(f"classes of first 5 images: {[class_names[i] for i in labels[:5].tolist()]}")


# Required on Windows when num_workers > 0: each worker process re-imports this
# file, and without this guard every worker would try to start its own workers.
if __name__ == "__main__":
    main()
