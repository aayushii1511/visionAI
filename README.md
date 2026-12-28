# VisionTrust AI

**Evaluating Uncertainty-Based Cascaded Image Classification Under Corruption Shift**

A two-model cascade saves computation by asking a second model for help only on some images. This project compares two ways of choosing those images, a **single confidence threshold** and a **window** around the answer/abstain boundary ([Xia & Bouganis, ICCV 2023](https://doi.org/10.1109/ICCV51070.2023.01593)), on clean CIFAR-100 and corrupted CIFAR-100-C images. It is a replication-and-extension study, not a new method.

**[Read the full report](docs/report.md)**

## Main findings

- **With equal use of the second model**, the window made fewer errors at every severity, in two independent model pairs. The gain was small (about 0.2 to 1.1 points).
- **With thresholds fixed on clean data**, the window was better on clean images, about level at severity 1, and worse from severity 2 upwards, where it also used the second model much less.
- **Neither rule kept its 80% coverage** on corrupted images. At severity 5, fewer than 52% were answered and over half of those answers were wrong.

Window minus single threshold, in percentage points of error at 80% coverage. **Negative means the window is better.** Severity 0 is clean.

| Severity | Fixed thresholds, pair A | Fixed thresholds, pair B | Equal use (20%), pair A | Equal use (20%), pair B |
|---|---|---|---|---|
| 0 | -1.11 | -0.90 | -1.09 | -0.86 |
| 1 | +0.15 | +0.05 | -0.78 | -0.88 |
| 2 | +0.51 | +0.55 | -0.75 | -0.80 |
| 3 | +0.72 | +0.76 | -0.64 | -0.67 |
| 4 | +0.88 | +0.82 | -0.59 | -0.54 |
| 5 | +0.86 | +1.07 | -0.39 | -0.34 |

Equal use was analysed after the first results for pair A (exploratory), and predicted in advance for pair B. Intervals are in the [report](docs/report.md).

![Window minus single threshold](docs/figures/window_minus_single.png)

## How it works

1. Model 1 (CIFAR ResNet-18) predicts and reports its confidence (largest softmax probability).
2. The gate decides whether model 2 (same design, different seed) also runs. If it does, their probabilities are averaged.
3. The system answers if the final confidence is high enough, otherwise it abstains.

Data: CIFAR-100 split into 40,000 training, 5,000 validation, 5,000 calibration and 10,000 test images. Thresholds come from the calibration split only.

## Limitations

One architecture and dataset family at 32×32 pixels, synthetic corruptions, and both model pairs share the same test images. Training accuracy is about 100% (logged for three of the four models) but validation accuracy is about 75%. Latency and FLOPs were not measured. Temperature-scaled confidence gave the same conclusions.

## Installation

Windows PowerShell, from the repository root (tested with Python 3.12, CPU only):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch torchvision
pip install -r requirements.txt
pip install -e .
python -m pytest tests -q
```

The tests need no dataset download.

## Reproducing the experiments

**1. Train the four models** (GPU needed; Google Colab's free T4 works):

```
python experiments/baseline/train_resnet18.py --seed 42
```

Repeat with seeds 43, 44 and 45. See [experiments/baseline/README.md](experiments/baseline/README.md). Record each `best.pt` SHA-256 in [research/research_log.md](research/research_log.md), because the gating script refuses checkpoints that are not listed there.

**2. Get CIFAR-100-C.** Download `CIFAR-100-C.tar` from [Zenodo](https://zenodo.org/records/3555552) (MD5 `11f0ed0f1191edbf9fa23466ae6021d3`) and unpack it to `datasets/raw/CIFAR-100-C`.

**3. Evaluate both pairs** (replace the four checkpoint paths with yours). This runs on a CPU but takes several hours per pair.

```powershell
# Pair A (seeds 42, 43)
python experiments/cascade/run_gating.py --stage1 seed42.pt --stage2 seed43.pt
python experiments/corruptions/run_test_evaluation.py --stage1 seed42.pt --stage2 seed43.pt
python experiments/corruptions/analyze_gating.py

# Pair B (seeds 44, 45)
python experiments/cascade/run_gating.py --stage1 seed44.pt --stage2 seed45.pt --output-dir experiments/cascade/outputs/E04_pair_b
python experiments/corruptions/run_test_evaluation.py --stage1 seed44.pt --stage2 seed45.pt --e04-dir experiments/cascade/outputs/E04_pair_b --output-dir experiments/corruptions/outputs/E05_pair_b
python experiments/corruptions/analyze_gating.py --results-dir experiments/corruptions/outputs/E05_pair_b
```

**4. Summaries and figures:**

```powershell
python experiments/corruptions/summarize_secondary.py
python experiments/corruptions/run_temperature_gating.py
python experiments/figures/make_figures.py
```

The scripts do not overwrite existing results. Checkpoints are not included in the repository, so retrained models will give close but not identical numbers.

## Repository layout

| Folder | Contents |
|---|---|
| `src/visiontrust/` | Data, model, training, calibration, gating and metric code |
| `experiments/` | Scripts that run each stage |
| `tests/` | Automated tests |
| `docs/` | Report, figures and result summaries |
| `research/` | Literature review, methodology and research log |

## Research records

- [Literature review](research/literature_review.md)
- [Methodology](research/methodology.md), including plans and predictions written before the results they cover
- [Research log](research/research_log.md), with every run
