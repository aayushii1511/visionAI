"""Tests for visiontrust.models (ResNet-18, CIFAR variant).

Everything runs on the CPU with random tensors, so no dataset or pretrained
weights are needed.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from visiontrust.models import build_model, build_resnet18

NUM_CLASSES = 100
# conv1 3*3*3*64 = 1,728 instead of 7*7*3*64 = 9,408, and fc 512*100 + 100 =
# 51,300 instead of 513,000. Standard ImageNet ResNet-18 has 11,689,512.
EXPECTED_NUM_PARAMS = 11_220_132

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@pytest.fixture(scope="module")
def model() -> nn.Module:
    torch.manual_seed(0)
    return build_resnet18(num_classes=NUM_CLASSES, pretrained=False).eval()


def test_model_construction(model):
    assert isinstance(model, nn.Module)
    assert model.fc.out_features == NUM_CLASSES


def test_cifar_stem(model):
    assert model.conv1.kernel_size == (3, 3)
    assert model.conv1.stride == (1, 1)
    assert model.conv1.padding == (1, 1)
    assert isinstance(model.maxpool, nn.Identity)


def test_parameter_count(model):
    assert sum(p.numel() for p in model.parameters()) == EXPECTED_NUM_PARAMS


def test_forward_pass_on_cpu_batch_of_128(model):
    images = torch.randn(128, 3, 32, 32)
    with torch.no_grad():
        logits = model(images)
    assert logits.shape == (128, NUM_CLASSES)  # exactly 100 logits per image
    assert logits.device.type == "cpu"
    assert logits.dtype == torch.float32
    assert torch.isfinite(logits).all()


def test_final_feature_map_is_4x4(model):
    # 32 -> 32 (stem) -> 32, 16, 8, 4 through layer1..layer4.
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        x = model.layer4(model.layer3(model.layer2(model.layer1(x))))
    assert x.shape == (2, 512, 4, 4)


def test_same_seed_gives_identical_weights():
    torch.manual_seed(42)
    a = build_resnet18()
    torch.manual_seed(42)
    b = build_resnet18()
    for (name, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(pa, pb), name


def test_pretrained_is_rejected():
    with pytest.raises(ValueError):
        build_resnet18(pretrained=True)


def test_invalid_num_classes_is_rejected():
    with pytest.raises(ValueError):
        build_resnet18(num_classes=0)


def test_build_model_from_default_config():
    with CONFIG_PATH.open(encoding="utf-8") as f:
        model_cfg = yaml.safe_load(f)["model"]
    model = build_model(**model_cfg)
    assert model.fc.out_features == model_cfg["num_classes"]


def test_build_model_rejects_unknown_architecture():
    with pytest.raises(ValueError):
        build_model("mobilenet_v3_small", num_classes=NUM_CLASSES)
