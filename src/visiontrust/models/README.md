# visiontrust.models

Code that builds the neural networks used in experiments.

## Implemented

- `build_model(architecture, num_classes, pretrained)`: returns the model named in the config's `model` section. Only `resnet18` is available so far.
- `build_resnet18(num_classes=100, pretrained=False)` in `resnet.py`: torchvision's ResNet-18, randomly initialised, with a **CIFAR stem**: 3×3 stride-1 first conv and no initial max-pool (the ImageNet version uses a 7×7 stride-2 conv plus max-pool). It has 11,220,132 parameters for 100 classes and outputs raw logits. Pretrained ImageNet weights are rejected. The rationale is in the module docstring.

## Not done

- A smaller first-stage model (for example MobileNetV3). Both cascade stages use ResNet-18.

## Notes

- Standard ResNet-18 has **no dropout layers**, so Monte Carlo Dropout needs dropout to be added. That changes the model and must be reported. See `research/methodology.md`.
