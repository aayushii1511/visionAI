"""The data split must not depend on the training seed."""

from __future__ import annotations

from test_cifar_data import (
    EXPECTED_CALIB_FINGERPRINT,
    EXPECTED_VAL_FINGERPRINT,
    LOADER_KWARGS,
    FakeCIFAR100,
)

from visiontrust.data import cifar, get_cifar100_dataloaders, indices_fingerprint
from visiontrust.training import resume_config_mismatches


def test_new_training_seed_keeps_the_same_split(monkeypatch, tmp_path):
    monkeypatch.setattr(cifar.datasets, "CIFAR100", FakeCIFAR100)
    loaders = get_cifar100_dataloaders(
        data_dir=tmp_path, **{**LOADER_KWARGS, "seed": 43}, split_seed=42
    )
    assert indices_fingerprint(loaders.val.dataset.indices) == EXPECTED_VAL_FINGERPRINT
    assert indices_fingerprint(loaders.calibration.dataset.indices) == EXPECTED_CALIB_FINGERPRINT
    assert loaders.train.generator.initial_seed() == 43


def test_old_checkpoint_without_split_seed_compares_by_training_seed():
    old = {"experiment": {"seed": 42}, "data": {}}
    new = {"experiment": {"seed": 42}, "data": {"split_seed": 42}}
    assert resume_config_mismatches(old, new) == []
    new["data"]["split_seed"] = 7
    assert any("data.split_seed" in m for m in resume_config_mismatches(old, new))
