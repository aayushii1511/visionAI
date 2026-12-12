"""Tests for visiontrust.data.cifar.

The real CIFAR-100 dataset is never downloaded here. ``torchvision.datasets.CIFAR100``
is replaced by ``FakeCIFAR100``: it reports the real sizes (50,000 / 10,000) but
creates each tiny 32x32 image on demand, so the tests are fast and use no disk.
"""

from __future__ import annotations

import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from visiontrust.data import cifar
from visiontrust.data.cifar import (
    CIFAR100DataLoaders,
    get_cifar100_dataloaders,
    indices_fingerprint,
    make_cifar100_split_indices,
    split_train_calibration_indices,
    split_train_val_indices,
)
from visiontrust.utils.device import resolve_device

NUM_TRAIN = 50_000
NUM_TEST = 10_000
VAL_SIZE = 5_000
CALIB_SIZE = 5_000
SEED = 42
CALIB_SEED = 2026

# Recorded on 2026-12-13 for the confirmed split (seed 42, calibration_seed 2026).
# If either value changes, the split has changed: do NOT just update the constant.
EXPECTED_VAL_FINGERPRINT = "54dfa5a1851a7a2a"
EXPECTED_CALIB_FINGERPRINT = "422688e1127aead3"


class FakeCIFAR100(torch.utils.data.Dataset):
    """Stand-in for torchvision's CIFAR100 with the same constructor and sizes."""

    def __init__(self, root, train=True, transform=None, download=False):
        self.root = root
        self.train = train
        self.transform = transform
        self.download = download

    def __len__(self) -> int:
        return NUM_TRAIN if self.train else NUM_TEST

    def __getitem__(self, index: int):
        # A solid-colour image whose colour depends on the index. That is
        # enough to run the real transforms.
        image = Image.new("RGB", (32, 32), color=(index % 256, (index // 256) % 256, 0))
        target = index % 100
        if self.transform is not None:
            image = self.transform(image)
        return image, target


LOADER_KWARGS = dict(
    batch_size=16,
    num_workers=0,
    validation_size=VAL_SIZE,
    seed=SEED,
    calibration_size=CALIB_SIZE,
    calibration_seed=CALIB_SEED,
)


@pytest.fixture
def loaders(monkeypatch, tmp_path):
    """Build the four DataLoaders using the fake dataset."""
    monkeypatch.setattr(cifar.datasets, "CIFAR100", FakeCIFAR100)
    return get_cifar100_dataloaders(data_dir=tmp_path, device="cpu", **LOADER_KWARGS)


@pytest.fixture(scope="module")
def split():
    return make_cifar100_split_indices(NUM_TRAIN, VAL_SIZE, SEED, CALIB_SIZE, CALIB_SEED)


# --- get_cifar100_dataloaders ------------------------------------------------


def test_returns_four_named_dataloaders(loaders):
    assert isinstance(loaders, CIFAR100DataLoaders)
    assert loaders._fields == ("train", "val", "calibration", "test")
    assert all(isinstance(loader, DataLoader) for loader in loaders)


def test_split_sizes(loaders):
    assert len(loaders.train.dataset) == 40_000
    assert len(loaders.val.dataset) == VAL_SIZE
    assert len(loaders.calibration.dataset) == CALIB_SIZE
    assert len(loaders.test.dataset) == NUM_TEST


def test_loader_splits_match_split_indices(loaders, split):
    assert loaders.train.dataset.indices == split.train
    assert loaders.val.dataset.indices == split.val
    assert loaders.calibration.dataset.indices == split.calibration


def test_test_set_is_official_test_split_only(loaders):
    # Train/val/calibration are subsets of the official *training* data ...
    for subset in (loaders.train.dataset, loaders.val.dataset, loaders.calibration.dataset):
        assert isinstance(subset, Subset)
        assert subset.dataset.train is True
    # ... and the test loader holds the official *test* data, unsplit.
    assert not isinstance(loaders.test.dataset, Subset)
    assert loaders.test.dataset.train is False


def test_transforms_augment_only_training_data(loaders):
    train_ops = [type(t) for t in loaders.train.dataset.dataset.transform.transforms]
    assert cifar.transforms.RandomCrop in train_ops
    assert cifar.transforms.RandomHorizontalFlip in train_ops

    for eval_dataset in (loaders.val.dataset.dataset, loaders.calibration.dataset.dataset, loaders.test.dataset):
        eval_ops = [type(t) for t in eval_dataset.transform.transforms]
        assert eval_ops == [cifar.transforms.ToTensor, cifar.transforms.Normalize]


def test_batch_shapes(loaders):
    for loader in loaders:
        images, labels = next(iter(loader))
        assert images.shape == (16, 3, 32, 32)
        assert images.dtype == torch.float32
        assert labels.shape == (16,)


def test_eval_preprocessing_is_deterministic(loaders):
    for subset in (loaders.val.dataset, loaders.calibration.dataset):
        first, _ = subset[0]
        second, _ = subset[0]
        assert torch.equal(first, second)


def test_shuffle_only_for_training(loaders):
    assert isinstance(loaders.train.sampler, torch.utils.data.RandomSampler)
    for loader in (loaders.val, loaders.calibration, loaders.test):
        assert isinstance(loader.sampler, torch.utils.data.SequentialSampler)


def test_pin_memory_follows_device(monkeypatch, tmp_path):
    monkeypatch.setattr(cifar.datasets, "CIFAR100", FakeCIFAR100)
    cpu_loaders = get_cifar100_dataloaders(data_dir=tmp_path, device="cpu", **LOADER_KWARGS)
    # Constructing a loader for "cuda" does not need a GPU; pinning only
    # happens when batches are actually loaded.
    cuda_loaders = get_cifar100_dataloaders(data_dir=tmp_path, device="cuda", **LOADER_KWARGS)
    assert not any(loader.pin_memory for loader in cpu_loaders)
    assert all(loader.pin_memory for loader in cuda_loaders)


def test_training_shuffle_order_is_reproducible(monkeypatch, tmp_path):
    monkeypatch.setattr(cifar.datasets, "CIFAR100", FakeCIFAR100)
    first = get_cifar100_dataloaders(data_dir=tmp_path, **LOADER_KWARGS)
    second = get_cifar100_dataloaders(data_dir=tmp_path, **LOADER_KWARGS)
    assert list(first.train.sampler) == list(second.train.sampler)


# --- the three-way split of the 50,000 training images -----------------------------


def test_three_way_split_sizes(split):
    assert (len(split.train), len(split.val), len(split.calibration)) == (40_000, 5_000, 5_000)


def test_three_way_split_has_no_overlap_and_covers_everything(split):
    train, val, calib = set(split.train), set(split.val), set(split.calibration)
    assert len(train) == len(split.train)  # no duplicates inside a split
    assert train.isdisjoint(val)
    assert train.isdisjoint(calib)
    assert val.isdisjoint(calib)
    assert train | val | calib == set(range(NUM_TRAIN))


def test_validation_indices_unchanged_by_calibration_split(split):
    # The validation subset must be exactly the original two-way split's.
    _, original_val = split_train_val_indices(NUM_TRAIN, VAL_SIZE, SEED)
    assert split.val == original_val
    assert indices_fingerprint(split.val) == EXPECTED_VAL_FINGERPRINT


def test_calibration_fingerprint_is_stable(split):
    assert indices_fingerprint(split.calibration) == EXPECTED_CALIB_FINGERPRINT


def test_calibration_comes_only_from_the_original_training_pool(split):
    original_pool, _ = split_train_val_indices(NUM_TRAIN, VAL_SIZE, SEED)
    assert set(split.calibration) | set(split.train) == set(original_pool)


def test_three_way_split_is_deterministic(split):
    again = make_cifar100_split_indices(NUM_TRAIN, VAL_SIZE, SEED, CALIB_SIZE, CALIB_SEED)
    assert again == split


def test_calibration_seed_changes_only_the_calibration_split(split):
    other = make_cifar100_split_indices(NUM_TRAIN, VAL_SIZE, SEED, CALIB_SIZE, CALIB_SEED + 1)
    assert other.val == split.val
    assert other.calibration != split.calibration


def test_calibration_split_is_independent_of_global_rng_state():
    pool, _ = split_train_val_indices(NUM_TRAIN, VAL_SIZE, SEED)
    torch.manual_seed(0)
    first = split_train_calibration_indices(pool, CALIB_SIZE, CALIB_SEED)
    torch.manual_seed(999)
    torch.rand(50)
    second = split_train_calibration_indices(pool, CALIB_SIZE, CALIB_SEED)
    assert first == second


@pytest.mark.parametrize("bad_size", [0, -1, 45_000, 45_001])
def test_calibration_split_rejects_invalid_size(bad_size):
    pool, _ = split_train_val_indices(NUM_TRAIN, VAL_SIZE, SEED)
    with pytest.raises(ValueError):
        split_train_calibration_indices(pool, bad_size, CALIB_SEED)


def test_indices_fingerprint_depends_on_contents():
    assert indices_fingerprint([1, 2, 3]) == indices_fingerprint([1, 2, 3])
    assert indices_fingerprint([1, 2, 3]) != indices_fingerprint([1, 2, 4])
    assert len(indices_fingerprint([1, 2, 3])) == 16


# --- split_train_val_indices (unchanged two-way split) -----------------------------


def test_split_is_reproducible_with_same_seed():
    assert split_train_val_indices(NUM_TRAIN, VAL_SIZE, SEED) == split_train_val_indices(
        NUM_TRAIN, VAL_SIZE, SEED
    )


def test_split_changes_with_different_seed():
    _, val_a = split_train_val_indices(NUM_TRAIN, VAL_SIZE, seed=0)
    _, val_b = split_train_val_indices(NUM_TRAIN, VAL_SIZE, seed=1)
    assert val_a != val_b


def test_split_is_independent_of_global_rng_state():
    torch.manual_seed(0)
    first = split_train_val_indices(NUM_TRAIN, VAL_SIZE, SEED)
    torch.manual_seed(12345)
    torch.rand(100)  # consume some global randomness
    second = split_train_val_indices(NUM_TRAIN, VAL_SIZE, SEED)
    assert first == second


@pytest.mark.parametrize("bad_size", [0, -1, NUM_TRAIN, NUM_TRAIN + 1])
def test_split_rejects_invalid_validation_size(bad_size):
    with pytest.raises(ValueError):
        split_train_val_indices(NUM_TRAIN, bad_size, SEED)


# --- resolve_device -----------------------------------------------------------


def test_resolve_device_auto_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == torch.device("cpu")


def test_resolve_device_auto_prefers_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == torch.device("cuda")


def test_resolve_device_explicit_cuda_without_gpu_raises(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        resolve_device("cuda")


def test_resolve_device_cpu():
    assert resolve_device("cpu") == torch.device("cpu")
