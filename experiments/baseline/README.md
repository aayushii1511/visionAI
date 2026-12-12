# experiments/baseline/

**Goal:** Train and evaluate a reproducible baseline classifier: ResNet-18 (CIFAR stem, trained from scratch) on clean CIFAR-100.

Covers experiment-plan Phases 2–3 (see `research/experiment_plan.md`).

## Scripts

| Script | Purpose |
|--------|---------|
| `inspect_cifar100_data.py` | Builds the CIFAR-100 loaders from the config and prints one batch. |
| `train_resnet18.py` | Trains ResNet-18 using `configs/default.yaml`. |

Run every script **from the project root**: the paths in the config are relative to it.

## `train_resnet18.py`

The run folder is `<paths.output_dir>/<experiment.name>_seed<seed>/`, i.e. `results/baseline_cifar100_resnet18_seed42/`:

```
config.yaml          config used, including command-line overrides and the validation/calibration split fingerprints
train.log            everything printed to the console
metrics.csv          one row per epoch
checkpoints/last.pt  latest epoch (used by --resume)
checkpoints/best.pt  epoch with the highest validation accuracy
```

| Option | Use |
|--------|-----|
| `--resume` | Continue an interrupted run from `last.pt`. |
| `--output-dir DIR` | Put run folders in `DIR` (e.g. Google Drive). |
| `--data-dir DIR` | Download/read CIFAR-100 in `DIR`. |
| `--run-name NAME` | Use a different run folder name. |
| `--synthetic`, `--epochs N`, `--max-batches N` | **Smoke tests only.** They add a suffix to the run name (`_synthetic`, `_ep2`, `_mb5`), so they never mix with the real run. |

Safety rules built into the script:
- Training uses only the **train** split (40,000 images). The best checkpoint is selected by **validation** accuracy (5,000 images). The **calibration** split (5,000, reserved for temperature scaling and gate thresholds) and the **test** set are never used. A unit test runs this script with calibration and test loaders that fail if they are touched.
- An existing run is never overwritten: without `--resume` the script stops if the run folder already has a checkpoint.
- `--resume` stops if seed, batch size, data split (including the calibration settings and both fingerprints), model or training settings differ from the checkpoint.

### Local smoke tests (laptop CPU)

```powershell
.\.venv\Scripts\python.exe experiments\baseline\train_resnet18.py --synthetic --epochs 2     # random images, ~40 s
.\.venv\Scripts\python.exe experiments\baseline\train_resnet18.py --epochs 1 --max-batches 5  # real CIFAR-100, ~1 min
```

A full epoch on a laptop CPU is far too slow; run the full training on a GPU.

### Full training on Google Colab

1. Runtime → Change runtime type → **GPU**.
2. In a notebook cell:

```python
from google.colab import drive
drive.mount('/content/drive')
```

```
!git clone https://github.com/<user>/<repo>.git /content/visionAI
%cd /content/visionAI
!pip install -e .
!python -m pytest tests -q
!python experiments/baseline/train_resnet18.py --output-dir /content/drive/MyDrive/visiontrust/results
```

- The log should show `Device: cuda (<GPU name>)`. If it shows `cpu`, the runtime has no GPU: stop and change the runtime type.
- CIFAR-100 downloads to `/content/visionAI/datasets/raw/` (fast local disk; re-downloaded in every new runtime).
- Checkpoints, metrics and logs go to Google Drive and survive disconnects.
- Check the logged `Split fingerprints: validation 54dfa5a1851a7a2a | calibration 422688e1127aead3`. If either differs, stop: the split is not the recorded one.

**After a disconnect**, start a new runtime, repeat the mount/clone/install cells, then run the same command with `--resume`:

```
!python experiments/baseline/train_resnet18.py --output-dir /content/drive/MyDrive/visiontrust/results --resume
```

## Status

- Data loading (40k/5k/5k split), model and training pipeline implemented and tested (66 unit tests), and smoke-tested on CPU.
- Full 100-epoch run: **not started** (planned on Google Colab GPU).
- Clean test-set evaluation script: not created yet.
