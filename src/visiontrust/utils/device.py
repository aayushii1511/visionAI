"""Device selection (CPU / CUDA) from the config's ``device`` setting."""

from __future__ import annotations

import torch


def resolve_device(device: str = "auto") -> torch.device:
    """Turn a config value such as ``"auto"``, ``"cpu"`` or ``"cuda"`` into a torch.device.

    ``"auto"`` picks CUDA when a GPU is available and falls back to the CPU
    otherwise. Any other value is passed straight to ``torch.device``.

    Raises:
        RuntimeError: If CUDA is requested explicitly but is not available.
    """
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"Device '{device}' was requested but CUDA is not available. "
            "Use 'auto' or 'cpu', or install a CUDA-enabled PyTorch build."
        )
    return resolved
