# experiments/uncertainty/

Checks on model outputs, using the calibration split.

| Script | What it does |
|--------|--------------|
| `check_inference.py` | Loads a checkpoint and confirms it reproduces the recorded validation accuracy |
| `fit_temperature.py` | Fits the temperature on the calibration split |

Cascade gating is in `experiments/cascade/`, and test and CIFAR-100-C evaluation in `experiments/corruptions/`. Results are in [docs/report.md](../../docs/report.md).
