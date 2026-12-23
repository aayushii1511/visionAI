"""CIFAR-100 data loading: reproducible train/validation/calibration split, transforms, DataLoaders.

The official CIFAR-100 training set (50,000 images) is split in two seeded steps:

1. 45,000 / 5,000 -> train pool / **validation** (seed = ``data.split_seed``).
   This step is unchanged from the original design, so the validation indices
   (fingerprint ``54dfa5a1851a7a2a`` for seed 42) stay exactly the same.
2. The 45,000-image pool -> 40,000 **train** / 5,000 **calibration**
   (seed = ``data.calibration_seed``).

Each split has one job: train = gradient updates, validation = checkpoint
selection, calibration = temperature scaling and gate thresholds (later).
The official test set (10,000 images) is kept completely separate.

Typical use (values come from ``configs/default.yaml``)::

    loaders = get_cifar100_dataloaders(
        data_dir=cfg["paths"]["data_dir"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        validation_size=cfg["data"]["validation_size"],
        seed=cfg["experiment"]["seed"],
        calibration_size=cfg["data"]["calibration_size"],
        calibration_seed=cfg["data"]["calibration_seed"],
        device=resolve_device(cfg["device"]),
    )
    loaders.train, loaders.val, loaders.calibration, loaders.test

On Windows, call this from inside an ``if __name__ == "__main__":`` block when
``num_workers > 0`` (see ``experiments/baseline/inspect_cifar100_data.py``).
"""

from __future__ import annotations

import hashlib
import logging
import random
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

logger = logging.getLogger(__name__)

# Per-channel (R, G, B) mean and standard deviation of the CIFAR-100 training
# images, after scaling pixels to [0, 1]. These are properties of the dataset,
# not experiment settings, so they live here rather than in the YAML config.
CIFAR100_MEAN: tuple[float, float, float] = (0.5071, 0.4865, 0.4409)
CIFAR100_STD: tuple[float, float, float] = (0.2673, 0.2564, 0.2762)

CIFAR100_IMAGE_SIZE = 32


def get_train_transform() -> transforms.Compose:
    """Return the augmentation pipeline for training images.

    Random crop (after 4-pixel zero padding) and random horizontal flip are
    the standard CIFAR augmentations. They are followed by conversion to a
    tensor and per-channel normalisation.
    """
    return transforms.Compose(
        [
            transforms.RandomCrop(CIFAR100_IMAGE_SIZE, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )


def get_eval_transform() -> transforms.Compose:
    """Return the deterministic preprocessing for validation and test images.

    No randomness: the same image always produces the same tensor, so
    validation and test metrics are comparable across runs.
    """
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )


def split_train_val_indices(
    num_samples: int, validation_size: int, seed: int
) -> tuple[list[int], list[int]]:
    """Randomly split ``range(num_samples)`` into training and validation indices.

    A dedicated ``torch.Generator`` seeded with ``seed`` produces the
    permutation, so the split depends only on these three arguments and not
    on any other random calls made elsewhere in the program.

    Args:
        num_samples: Total number of samples to split (50,000 for CIFAR-100).
        validation_size: Number of samples to put in the validation subset.
        seed: Random seed for the permutation.

    Returns:
        ``(train_indices, val_indices)``, each sorted in ascending order.
        Together they cover every index exactly once.

    Raises:
        ValueError: If ``validation_size`` is not between 1 and ``num_samples - 1``.
    """
    if not 0 < validation_size < num_samples:
        raise ValueError(
            f"validation_size must be between 1 and {num_samples - 1}, "
            f"got {validation_size}."
        )

    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(num_samples, generator=generator).tolist()

    val_indices = sorted(permutation[:validation_size])
    train_indices = sorted(permutation[validation_size:])
    return train_indices, val_indices


def split_train_calibration_indices(
    train_pool: Sequence[int], calibration_size: int, seed: int
) -> tuple[list[int], list[int]]:
    """Randomly move ``calibration_size`` indices from ``train_pool`` into a calibration subset.

    A dedicated, seeded ``torch.Generator`` permutes the *positions* of the
    pool, so the result depends only on the pool (in its given order), the
    size and the seed. Every returned index comes from ``train_pool``, so the
    calibration subset can never overlap with anything outside the pool
    (e.g. the validation indices).

    Returns:
        ``(train_indices, calibration_indices)``, each sorted in ascending order.

    Raises:
        ValueError: If ``calibration_size`` is not between 1 and ``len(train_pool) - 1``.
    """
    pool_size = len(train_pool)
    if not 0 < calibration_size < pool_size:
        raise ValueError(
            f"calibration_size must be between 1 and {pool_size - 1}, got {calibration_size}."
        )

    generator = torch.Generator().manual_seed(seed)
    positions = torch.randperm(pool_size, generator=generator).tolist()

    calibration_indices = sorted(train_pool[p] for p in positions[:calibration_size])
    train_indices = sorted(train_pool[p] for p in positions[calibration_size:])
    return train_indices, calibration_indices


class CIFAR100SplitIndices(NamedTuple):
    """Indices into the official 50,000-image CIFAR-100 training set."""

    train: list[int]
    val: list[int]
    calibration: list[int]


def make_cifar100_split_indices(
    num_samples: int,
    validation_size: int,
    validation_seed: int,
    calibration_size: int,
    calibration_seed: int,
) -> CIFAR100SplitIndices:
    """Build the train / validation / calibration split in two seeded steps.

    Step 1 is :func:`split_train_val_indices` exactly as before (so validation
    is unchanged); step 2 splits the remaining sorted pool with
    :func:`split_train_calibration_indices`. The three subsets are disjoint
    and together cover ``range(num_samples)`` exactly once.
    """
    pool, val = split_train_val_indices(num_samples, validation_size, validation_seed)
    train, calibration = split_train_calibration_indices(pool, calibration_size, calibration_seed)
    return CIFAR100SplitIndices(train=train, val=val, calibration=calibration)


def indices_fingerprint(indices: Sequence[int]) -> str:
    """Short SHA-256 fingerprint of a list of indices (equal fingerprint = identical split).

    Recorded in each run's config so that later scripts (temperature scaling,
    gate thresholds) can prove they use exactly the same split.
    """
    return hashlib.sha256(",".join(map(str, indices)).encode()).hexdigest()[:16]


class CIFAR100DataLoaders(NamedTuple):
    """The four CIFAR-100 DataLoaders, accessed by name to avoid mix-ups.

    Only ``train`` and ``val`` may be given to the training loop.
    """

    train: DataLoader
    val: DataLoader
    calibration: DataLoader
    test: DataLoader


def seed_worker(worker_id: int) -> None:
    """Seed Python's and NumPy's RNGs inside each DataLoader worker process.

    PyTorch already gives each worker its own torch seed (derived from the
    DataLoader's generator). This copies that seed into ``random`` and
    ``numpy`` too, in case any transform uses them.

    It must be a module-level function rather than a lambda: on Windows,
    worker processes are started with "spawn" and Python has to pickle
    (serialise) the function to send it to each worker.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def _make_loader(
    dataset: torch.utils.data.Dataset,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    pin_memory: bool,
    seed: int,
) -> DataLoader:
    """Build a DataLoader with the shared reproducibility/multiprocessing settings."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        # Keep worker processes alive between epochs. Starting workers is
        # slow on Windows (each one re-imports Python and torch).
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        # Controls the shuffle order and the per-worker seeds, so the order
        # of training batches is reproducible for a given seed.
        generator=torch.Generator().manual_seed(seed),
    )


def get_cifar100_dataloaders(
    data_dir: str | Path,
    batch_size: int,
    num_workers: int,
    validation_size: int,
    seed: int,
    *,
    calibration_size: int,
    calibration_seed: int,
    device: str | torch.device = "cpu",
    download: bool = True,
    split_seed: int | None = None,
) -> CIFAR100DataLoaders:
    """Create CIFAR-100 training, validation, calibration and test DataLoaders.

    - Training, validation and calibration subsets all come from the official
      50,000-image training set, split by :func:`make_cifar100_split_indices`.
    - The test loader wraps the official 10,000-image test set and nothing else.
    - Training images are augmented; validation, calibration and test images are not.
    - Only the training loader shuffles.

    Args:
        data_dir: Folder where CIFAR-100 is stored (or will be downloaded to).
        batch_size: Number of images per batch.
        num_workers: Number of DataLoader worker processes (0 = load in the
            main process, the simplest and safest option on Windows).
        validation_size: Number of training images to hold out for validation.
        seed: Seed for the training shuffle order (and for the split if
            ``split_seed`` is None).
        calibration_size: Number of images moved from the training pool into
            the calibration subset.
        calibration_seed: Seed for the training/calibration split.
        device: Device the batches will be moved to. Only used to decide
            whether to enable ``pin_memory`` (useful for CUDA, pointless for CPU).
        download: Download CIFAR-100 into ``data_dir`` if it is not there yet.
        split_seed: Seed for the train/validation split. Keep it fixed when
            training several models, so they all see the same images.

    Returns:
        A :class:`CIFAR100DataLoaders` with fields ``train``, ``val``,
        ``calibration`` and ``test``.
    """
    data_dir = Path(data_dir)
    pin_memory = torch.device(device).type == "cuda"
    split_seed = seed if split_seed is None else split_seed

    # Two views of the same official training images, differing only in their
    # transform. Train indices use the augmenting view; validation and
    # calibration indices use the deterministic view.
    train_view = datasets.CIFAR100(
        root=data_dir, train=True, transform=get_train_transform(), download=download
    )
    eval_view = datasets.CIFAR100(
        root=data_dir, train=True, transform=get_eval_transform(), download=False
    )
    test_set = datasets.CIFAR100(
        root=data_dir, train=False, transform=get_eval_transform(), download=download
    )

    split = make_cifar100_split_indices(
        len(train_view), validation_size, split_seed, calibration_size, calibration_seed
    )
    train_subset = Subset(train_view, split.train)
    val_subset = Subset(eval_view, split.val)
    calibration_subset = Subset(eval_view, split.calibration)

    logger.info(
        "CIFAR-100 split (split_seed=%d, calibration_seed=%d): %d train, %d validation, "
        "%d calibration, %d test images.",
        split_seed,
        calibration_seed,
        len(train_subset),
        len(val_subset),
        len(calibration_subset),
        len(test_set),
    )

    common = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        seed=seed,
    )
    return CIFAR100DataLoaders(
        train=_make_loader(train_subset, shuffle=True, **common),
        val=_make_loader(val_subset, shuffle=False, **common),
        calibration=_make_loader(calibration_subset, shuffle=False, **common),
        test=_make_loader(test_set, shuffle=False, **common),
    )
