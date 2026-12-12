"""Model definitions and builders for VisionTrust AI.

Implemented so far: ResNet-18 with a CIFAR (32x32) stem.
"""

from torch import nn

from visiontrust.models.resnet import build_resnet18

__all__ = ["build_model", "build_resnet18"]


def build_model(architecture: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    """Build the model named in the config's ``model`` section.

    Example::

        model = build_model(**cfg["model"])  # architecture, num_classes, pretrained

    Raises:
        ValueError: If ``architecture`` is not implemented yet.
    """
    if architecture == "resnet18":
        return build_resnet18(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(
        f"Unknown or not-yet-implemented architecture {architecture!r}. "
        "Available: 'resnet18'."
    )
