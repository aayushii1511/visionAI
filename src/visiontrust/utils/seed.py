"""Seeding of all random number generators, for reproducible runs."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch (CPU and every CUDA device).

    Args:
        seed: The seed value (``experiment.seed`` in the config).
        deterministic: If True (``experiment.deterministic``), also ask PyTorch
            and cuDNN for deterministic algorithms. This can make GPU training
            slower. A few CUDA operations have no deterministic version; for
            those PyTorch prints a warning instead of failing (``warn_only``),
            so GPU results may still differ very slightly between runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds all CUDA devices

    if deterministic:
        # Needed by cuBLAS for deterministic matrix multiplications on CUDA.
        # It must be set before the first CUDA operation.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
