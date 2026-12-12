"""ResNet-18 adapted for 32x32 CIFAR images.

We start from torchvision's standard ResNet-18 (randomly initialised, no
pretrained weights) and change only its *stem*, the first layers that process
the raw image:

=================  ==============================  ==============================
Layer              ImageNet ResNet-18 (224x224)    CIFAR ResNet-18 (32x32)
=================  ==============================  ==============================
``conv1``          7x7 conv, stride 2, padding 3   3x3 conv, stride 1, padding 1
``maxpool``        3x3 max-pool, stride 2          removed (``nn.Identity``)
``fc``             512 -> 1000                     512 -> ``num_classes``
=================  ==============================  ==============================

Why: the ImageNet stem shrinks the image 4x before the first residual block
(224 -> 56). On a 32x32 image that would leave only 8x8 feature maps after the
stem and 1x1 at the end, throwing away most spatial detail. With the CIFAR
stem the residual stages see 32 -> 16 -> 8 -> 4 pixels instead. All residual
blocks are unchanged. This is the variant used in most CIFAR papers.

The model returns raw **logits** (no softmax). Softmax, temperature scaling
and uncertainty scores are applied later, outside the model, so calibration
methods can work on the same logits.
"""

from __future__ import annotations

from torch import nn
from torchvision.models import ResNet, resnet18


def build_resnet18(num_classes: int = 100, pretrained: bool = False) -> ResNet:
    """Build a randomly initialised ResNet-18 with a CIFAR (32x32) stem.

    Weight initialisation uses PyTorch's global random generator. For
    reproducible weights, call ``torch.manual_seed(seed)`` before this function.

    Args:
        num_classes: Number of output logits (100 for CIFAR-100).
        pretrained: Must be ``False``. ImageNet weights are not supported: they
            were trained with the 7x7 ImageNet stem we replace, and the project
            trains every model from scratch (see ``research/methodology.md``).

    Returns:
        A ``torchvision.models.ResNet`` mapping ``(N, 3, 32, 32)`` images to
        ``(N, num_classes)`` logits.

    Raises:
        ValueError: If ``pretrained`` is True or ``num_classes`` is not positive.
    """
    if pretrained:
        raise ValueError(
            "pretrained=True is not supported: ImageNet weights do not match the "
            "CIFAR stem, and this project trains from scratch."
        )
    if num_classes < 1:
        raise ValueError(f"num_classes must be positive, got {num_classes}.")

    # weights=None -> random initialisation, nothing is downloaded.
    model = resnet18(weights=None, num_classes=num_classes)

    # CIFAR stem: keep the full 32x32 resolution going into the first block.
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()

    # Initialise the new conv the same way torchvision initialises every
    # other conv layer in ResNet, so the whole network is consistent.
    nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")

    return model
