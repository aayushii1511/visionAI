"""Run a trained checkpoint on data and collect its raw logits.

"Inference" means using the model without training it. Calibration, confidence
scores, metrics and cascade gates all start from the logits (the 100 raw scores
per image), so they are produced once here and reused.

Nothing in this module changes model weights or writes to a checkpoint.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from visiontrust.data import CIFAR100DataLoaders, get_cifar100_dataloaders, indices_fingerprint
from visiontrust.models import build_model
from visiontrust.training import load_checkpoint


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 checksum of a file, reading it in 1 MiB pieces."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model_from_checkpoint(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the model described inside a checkpoint and load its weights.

    The architecture comes from the config stored in the checkpoint, not from
    ``configs/default.yaml``, which may have changed since training.

    Returns:
        ``(model, checkpoint)``. The model is on ``device`` and in eval mode.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the checkpoint has no model config or an unknown format.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = load_checkpoint(path)
    model_config = checkpoint.get("config", {}).get("model")
    if not model_config:
        raise ValueError(f"Checkpoint {path} does not contain a model config.")

    model = build_model(**model_config)
    model.load_state_dict(checkpoint["model_state"])  # strict: every weight must match
    # eval(): BatchNorm uses the statistics stored during training.
    model.to(device).eval()
    return model, checkpoint


@torch.inference_mode()
def collect_logits(
    model: nn.Module, loader: DataLoader, device: str | torch.device = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``model`` over every batch of ``loader`` without tracking gradients.

    Returns:
        ``(logits, labels)`` on the CPU, with shapes ``(N, classes)`` and ``(N,)``,
        in the loader's order.

    Raises:
        ValueError: If the model is in training mode or the loader is empty.
    """
    if model.training:
        raise ValueError("Call model.eval() before collecting logits.")
    all_logits, all_labels = [], []
    for images, labels in loader:
        all_logits.append(model(images.to(device)).float().cpu())
        all_labels.append(labels.cpu())
    if not all_logits:
        raise ValueError("The loader produced no batches.")
    return torch.cat(all_logits), torch.cat(all_labels)


def loaders_from_checkpoint(
    checkpoint: dict[str, Any],
    data_dir: str | Path,
    num_workers: int = 2,
    device: str | torch.device = "cpu",
) -> CIFAR100DataLoaders:
    """Recreate the data splits used to train a checkpoint and verify them.

    Raises:
        ValueError: If the validation or calibration split differs from the one
            recorded in the checkpoint.
    """
    config = checkpoint["config"]
    data = config["data"]
    loaders = get_cifar100_dataloaders(
        data_dir=data_dir,
        batch_size=data["batch_size"],
        num_workers=num_workers,
        validation_size=data["validation_size"],
        seed=config["experiment"]["seed"],
        calibration_size=data["calibration_size"],
        calibration_seed=data["calibration_seed"],
        device=device,
        # Checkpoints from before split_seed existed (E01) split with the training seed.
        split_seed=data.get("split_seed", config["experiment"]["seed"]),
    )
    verify_split_fingerprints(config, loaders)
    return loaders


def verify_split_fingerprints(config: dict[str, Any], loaders: CIFAR100DataLoaders) -> None:
    """Check that the loaders hold exactly the splits recorded at training time."""
    run = config.get("run", {})
    for key, loader in (("val_split_sha256", loaders.val), ("calib_split_sha256", loaders.calibration)):
        expected = run.get(key)
        actual = indices_fingerprint(loader.dataset.indices)
        if expected != actual:
            raise ValueError(f"Split mismatch for {key}: checkpoint has {expected!r}, data gives {actual!r}.")
