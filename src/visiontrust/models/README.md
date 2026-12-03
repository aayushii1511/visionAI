# visiontrust.models

Code that builds the neural networks used in experiments.

## Planned contents (not implemented)

- A single builder function, e.g. `build_model(architecture, num_classes, ...)`, that returns a model chosen by the config.
- **ResNet-18 adapted for CIFAR (provisional decision).** The torchvision ResNet-18 was designed for 224×224 ImageNet images. On 32×32 CIFAR images it is common to change the first layer (3×3 conv, no initial max-pool). Whichever version we choose must be documented and justified.
- **MobileNetV3** (Small and/or Large) as the lightweight model(s).

## Notes

- Standard ResNet-18 has **no dropout layers**, so Monte Carlo Dropout needs dropout to be added. That changes the model and must be reported. See `research/methodology.md`.
