"""Tests for visiontrust.evaluation.inference (synthetic data, no download)."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from visiontrust.data import indices_fingerprint
from visiontrust.evaluation.inference import (
    collect_logits,
    file_sha256,
    load_model_from_checkpoint,
    verify_split_fingerprints,
)
from visiontrust.models import build_resnet18
from visiontrust.training import build_optimizer, build_scheduler, save_checkpoint

MODEL_CONFIG = {"architecture": "resnet18", "num_classes": 100, "pretrained": False}


def make_checkpoint(path):
    torch.manual_seed(0)
    model = build_resnet18()
    optimizer = build_optimizer(model, "sgd", learning_rate=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = build_scheduler(optimizer, "cosine", epochs=1)
    save_checkpoint(
        path, model=model, optimizer=optimizer, scheduler=scheduler, epoch=1, best_val_acc=0.5,
        best_epoch=1, seed=0, config={"model": MODEL_CONFIG}, history=[],
    )
    return model.eval()


def test_loaded_model_gives_identical_logits_and_leaves_file_unchanged(tmp_path):
    path = tmp_path / "best.pt"
    original = make_checkpoint(path)
    before = file_sha256(path)
    images = torch.randn(4, 3, 32, 32)

    torch.manual_seed(123)  # a different random state must not matter
    loaded, checkpoint = load_model_from_checkpoint(path)

    assert not loaded.training
    assert checkpoint["best_val_acc"] == 0.5
    with torch.no_grad():
        assert torch.equal(loaded(images), original(images))
    assert file_sha256(path) == before


def test_missing_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model_from_checkpoint(tmp_path / "nothing.pt")


def test_collect_logits_keeps_order_and_does_not_update_batchnorm():
    model = nn.Sequential(nn.Flatten(), nn.BatchNorm1d(4), nn.Linear(4, 3)).eval()
    images = torch.randn(10, 1, 2, 2)
    labels = torch.arange(10) % 3
    running_mean = model[1].running_mean.clone()

    logits, out_labels = collect_logits(model, DataLoader(TensorDataset(images, labels), batch_size=4))

    with torch.no_grad():
        torch.testing.assert_close(logits, model(images))
    assert torch.equal(out_labels, labels)
    assert torch.equal(model[1].running_mean, running_mean)
    assert not logits.requires_grad


def test_collect_logits_rejects_training_mode():
    loader = DataLoader(TensorDataset(torch.zeros(2, 4), torch.zeros(2)), batch_size=2)
    with pytest.raises(ValueError, match="eval"):
        collect_logits(nn.Linear(4, 3).train(), loader)


def test_file_sha256_matches_hashlib(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"visiontrust")
    assert file_sha256(path) == hashlib.sha256(b"visiontrust").hexdigest()


def test_split_fingerprint_mismatch_raises():
    dataset = TensorDataset(torch.zeros(6))
    val = DataLoader(Subset(dataset, [0, 1]))
    calibration = DataLoader(Subset(dataset, [2, 3]))
    loaders = SimpleNamespace(val=val, calibration=calibration)
    good = {"run": {"val_split_sha256": indices_fingerprint([0, 1]),
                    "calib_split_sha256": indices_fingerprint([2, 3])}}

    verify_split_fingerprints(good, loaders)  # no error
    good["run"]["calib_split_sha256"] = indices_fingerprint([4, 5])
    with pytest.raises(ValueError, match="calib_split_sha256"):
        verify_split_fingerprints(good, loaders)
