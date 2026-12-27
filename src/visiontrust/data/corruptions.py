"""CIFAR-100-C loading (Hendrycks & Dietterich, 2019).

Each ``<corruption>.npy`` holds 50,000 uint8 images: the 10,000 official test
images at severity 1, then at severity 2, and so on up to 5. ``labels.npy``
holds the matching labels. This is test data: never fit or tune anything on it.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from visiontrust.data.cifar import CIFAR100_MEAN, CIFAR100_STD

# The 15 corruptions of the standard benchmark; averages use these only.
MAIN_CORRUPTIONS = (
    "gaussian_noise", "shot_noise", "impulse_noise", "defocus_blur", "glass_blur",
    "motion_blur", "zoom_blur", "snow", "frost", "fog", "brightness", "contrast",
    "elastic_transform", "pixelate", "jpeg_compression",
)
EXTRA_CORRUPTIONS = ("speckle_noise", "gaussian_blur", "spatter", "saturate")
TEST_SIZE = 10_000


def load_corruption(folder: str | Path, name: str, severity: int) -> np.ndarray:
    """Return the 10,000 test images of one corruption at one severity (1 to 5)."""
    if not 1 <= severity <= 5:
        raise ValueError(f"severity must be 1 to 5, got {severity}.")
    images = np.load(Path(folder) / f"{name}.npy", mmap_mode="r")
    if images.shape != (5 * TEST_SIZE, 32, 32, 3) or images.dtype != np.uint8:
        raise ValueError(f"Unexpected data in {name}.npy: {images.shape}, {images.dtype}.")
    return np.array(images[(severity - 1) * TEST_SIZE : severity * TEST_SIZE])


def check_labels(folder: str | Path, test_labels: np.ndarray) -> None:
    """Check that CIFAR-100-C is in the same order as the clean test set."""
    labels = np.load(Path(folder) / "labels.npy")
    if not np.array_equal(labels, np.tile(np.asarray(test_labels), 5)):
        raise ValueError("CIFAR-100-C labels do not match the test set order.")


def preprocess(images: np.ndarray) -> torch.Tensor:
    """uint8 (N, 32, 32, 3) to normalised float (N, 3, 32, 32), as at evaluation time."""
    x = torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(CIFAR100_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR100_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def batches(images: np.ndarray, labels: torch.Tensor, batch_size: int = 256) -> Iterator:
    """Yield (preprocessed images, labels) batches in order."""
    for start in range(0, len(images), batch_size):
        yield preprocess(images[start : start + batch_size]), labels[start : start + batch_size]
