"""The training script must never consume the calibration or test loaders.

The real ``experiments/baseline/train_resnet18.py`` is run end to end (one tiny
epoch of ResNet-18 on CPU). CIFAR-100 loading is replaced by small synthetic
train/val loaders, while the calibration and test loaders are "booby-trapped":
iterating over them fails the test immediately.
"""

from __future__ import annotations

import importlib.util
import inspect
import logging
import sys
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from visiontrust.data import CIFAR100DataLoaders
from visiontrust.training import fit
from visiontrust.training.checkpoint import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments" / "baseline" / "train_resnet18.py"
CONFIG = ROOT / "configs" / "default.yaml"


class ForbiddenLoader:
    """Looks like a DataLoader with a dataset, but fails if anyone iterates over it."""

    def __init__(self, name: str, size: int):
        self.name = name
        self.dataset = Subset(TensorDataset(torch.zeros(size, 1)), list(range(size)))

    def __iter__(self):
        raise AssertionError(f"The {self.name} loader must not be used during training.")

    def __len__(self):
        raise AssertionError(f"The {self.name} loader must not be used during training.")


def tiny_subset_loader(num: int, data_seed: int, shuffle: bool) -> DataLoader:
    """Small random 32x32 images wrapped in a Subset, like the real train/val loaders."""
    g = torch.Generator().manual_seed(data_seed)
    data = TensorDataset(torch.randn(num, 3, 32, 32, generator=g), torch.randint(0, 100, (num,), generator=g))
    return DataLoader(Subset(data, list(range(num))), batch_size=16, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(0))


@pytest.fixture
def script_module():
    spec = importlib.util.spec_from_file_location("train_resnet18_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def clean_global_state():
    yield
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler, logging.FileHandler):
            handler.close()
            root.removeHandler(handler)


def test_fit_accepts_only_train_and_val_loaders():
    params = set(inspect.signature(fit).parameters)
    assert {"train_loader", "val_loader"} <= params
    assert not any("calib" in p or "test" in p for p in params)


def test_training_script_never_iterates_calibration_or_test(script_module, monkeypatch, tmp_path, clean_global_state):
    calls = {}

    def fake_get_cifar100_dataloaders(**kwargs):
        calls.update(kwargs)
        return CIFAR100DataLoaders(
            train=tiny_subset_loader(32, data_seed=0, shuffle=True),
            val=tiny_subset_loader(16, data_seed=1, shuffle=False),
            calibration=ForbiddenLoader("calibration", 5_000),
            test=ForbiddenLoader("test", 10_000),
        )

    monkeypatch.setattr(script_module, "get_cifar100_dataloaders", fake_get_cifar100_dataloaders)
    monkeypatch.setattr(sys, "argv", [
        "train_resnet18.py", "--config", str(CONFIG), "--epochs", "1", "--max-batches", "1",
        "--output-dir", str(tmp_path), "--data-dir", str(tmp_path / "data"),
    ])

    script_module.main()  # would raise AssertionError if calibration/test were iterated

    # The calibration settings were taken from the config ...
    assert calls["calibration_size"] == 5000 and calls["calibration_seed"] == 2026
    assert calls["seed"] == 42 and calls["split_seed"] == 42
    # ... training completed, and both split fingerprints were recorded in the checkpoint's config.
    run_dir = next(tmp_path.glob("baseline_cifar100_resnet18_seed42_ep1_mb1"))
    state = load_checkpoint(run_dir / "checkpoints" / "last.pt")
    assert state["epoch"] == 1
    assert set(state["config"]["run"]) >= {"val_split_sha256", "calib_split_sha256"}
