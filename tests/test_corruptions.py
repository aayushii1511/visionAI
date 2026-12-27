"""CIFAR-100-C loading tests on tiny fake files."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from PIL import Image

from visiontrust.data import corruptions
from visiontrust.data.cifar import get_eval_transform


def test_preprocess_matches_the_evaluation_transform():
    images = np.random.default_rng(0).integers(0, 256, (3, 32, 32, 3), dtype=np.uint8)
    expected = torch.stack([get_eval_transform()(Image.fromarray(i)) for i in images])
    assert torch.allclose(corruptions.preprocess(images), expected)


def test_severity_selects_the_right_block(tmp_path, monkeypatch):
    monkeypatch.setattr(corruptions, "TEST_SIZE", 4)
    images = np.repeat(np.arange(1, 6, dtype=np.uint8), 4)[:, None, None, None] * np.ones((1, 32, 32, 3), np.uint8)
    np.save(tmp_path / "fog.npy", images)
    assert (corruptions.load_corruption(tmp_path, "fog", 3) == 3).all()
    with pytest.raises(ValueError):
        corruptions.load_corruption(tmp_path, "fog", 0)


def test_label_order_is_checked(tmp_path):
    np.save(tmp_path / "labels.npy", np.tile([1, 2, 3], 5))
    corruptions.check_labels(tmp_path, np.array([1, 2, 3]))
    with pytest.raises(ValueError):
        corruptions.check_labels(tmp_path, np.array([3, 2, 1]))
