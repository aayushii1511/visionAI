"""VisionTrust AI: evaluating uncertainty-based cascaded image classification under corruption shift.

This is the top-level package. Reusable code is organised in subpackages:

- ``data``: CIFAR-100 loaders (implemented)
- ``models``: model builders, ResNet-18 with CIFAR stem (implemented)
- ``training``: training loop, checkpoints, metrics CSV (implemented)
- ``utils``: seeding, config loading, device selection (implemented)
- ``uncertainty``: confidence / uncertainty scores (planned)
- ``calibration``: post-hoc calibration, e.g. temperature scaling (planned)
- ``evaluation``: metrics for calibration, selective prediction, cascades, cost (planned)

See the project README for the current status.
"""

__version__ = "0.1.0"
