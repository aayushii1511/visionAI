# VisionTrust AI

**Evaluating Uncertainty-Based Cascaded Image Classification Under Corruption Shift**

> **Status: Baseline training pipeline implemented.** CIFAR-100 data loading, a CIFAR-adapted ResNet-18 and the training pipeline (checkpointing, resume, CSV metrics) are implemented and unit-tested. **No full training run has been done and no experimental results exist yet.** CIFAR-100-C loading, calibration, cascade gating and evaluation are not implemented. Nothing in this repository should be read as a finding.

---

## 1. Overview

VisionTrust AI is an academic research project. It is a **replication-and-extension empirical study** of **uncertainty-based cascaded image classification**:

1. A first-stage classifier makes a prediction and reports its confidence.
2. A **gate** uses that confidence to **accept** the prediction, **escalate** the image to a stronger second-stage model, or **abstain** (give no prediction).
3. The gates are tuned on clean data, and the study measures how they behave under **corruption shift**, i.e. images corrupted by noise, blur, weather or compression (CIFAR-100-C).

The study compares **single-threshold gating** (accept / escalate) with **window-based gating** (accept / escalate / abstain). It does **not** claim that either gating mechanism is a new algorithm.

## 2. Research Motivation

Running a large model on every image is expensive. A cascade saves compute by escalating only uncertain images. This works only if the first model's confidence is a reliable signal. Deep classifiers are often confident even when wrong, and this tends to get worse when test images differ from the training images. A gate tuned on clean images may therefore accept too many wrong predictions, or escalate and abstain far more often than planned, exactly when the input is corrupted.

## 3. Problem Statement

When the confidence-based gates of a two-stage cascade are tuned on clean data:

- How do accuracy, confidence and calibration change under corruption shift?
- How well does confidence separate correct from incorrect predictions under shift?
- How do window-based and single-threshold gating compare in selective risk, coverage, escalation rate and computational cost?
- Do clean-tuned thresholds stay suitable as corruption severity increases?

> **Novelty has not been established.** The work being replicated must be identified and cited, and the literature review is still in progress (see [research/literature_review.md](research/literature_review.md)).

## 4. Research Questions (preliminary)

| ID | Question |
|----|----------|
| RQ1 | How does corruption shift (CIFAR-100-C, severities 1–5) affect the accuracy, confidence and calibration of a CIFAR-100 classifier? |
| RQ2 | How well do confidence scores (MSP, temperature-scaled MSP) separate correct from incorrect predictions under corruption shift? |
| RQ3 | How do window-based gating (accept / escalate / abstain) and single-threshold gating compare in selective risk, coverage, escalation rate and computational cost on clean and corrupted data? |
| RQ4 | Do gating thresholds chosen on clean calibration data remain suitable under corruption shift? |

Details and hypotheses: [research/research_questions.md](research/research_questions.md).

## 5. Experimental Setup

| Component | Choice | Status |
|-----------|--------|--------|
| Framework | PyTorch / torchvision | ✅ Confirmed |
| Training / clean evaluation data | CIFAR-100: 40k train / 5k validation (checkpoint selection) / 5k calibration (temperature, thresholds) / 10k test (reporting only) | ✅ Confirmed, implemented |
| Corruption benchmark | CIFAR-100-C, severities 1–5, evaluation only | ✅ Confirmed, not implemented |
| First-stage model | ResNet-18 with CIFAR stem (3×3 conv, stride 1, no max-pool), from scratch | ✅ Confirmed, implemented |
| Second-stage model | To be decided | ⏳ |
| Baseline recipe | 100 epochs, batch 128, SGD (lr 0.1, momentum 0.9, weight decay 5e-4), cosine schedule, seed 42, deterministic | ✅ Confirmed, implemented |
| Gating rules | Single-threshold vs. window-based, thresholds tuned on the clean calibration split | ✅ Confirmed scope, not implemented |

### Evaluation metrics

- **Classification:** accuracy (per model and for the cascade)
- **Confidence and calibration:** mean confidence, Expected Calibration Error (15 bins, provisional), Brier score, reliability diagrams
- **Selective prediction:** coverage, selective risk, risk–coverage curves
- **Cascade:** escalation rate, abstention rate, escalation aim (definition pending)
- **Cost:** parameters, latency, throughput, expected cost per image

Full definitions: [research/methodology.md](research/methodology.md).

## 6. Planned Workflow

1. Verify the environment (local CPU ✅, Colab GPU ⏳)
2. Train the ResNet-18 baseline on CIFAR-100
3. Evaluate on the clean test set and save logits
4. Evaluate on CIFAR-100-C (all corruption types and severities) and save logits
5. Measure calibration, before and after temperature scaling
6. Train the second-stage model with the same recipe
7. Evaluate single-threshold and window-based gating from the saved logits
8. Measure computational cost
9. Analyse the results and write a paper-style report

The detailed plan is in [research/experiment_plan.md](research/experiment_plan.md) and the milestones are in [docs/development_roadmap.md](docs/development_roadmap.md).

## 7. Repository Structure

```
.
├── README.md                 Project overview (this file)
├── requirements.txt          Python dependencies (PyTorch installed separately)
├── pyproject.toml            Package metadata so `visiontrust` is importable
├── .gitignore                Files Git should never track
├── .env.example              Note: no environment variables are used yet
├── configs/                  YAML experiment configurations
├── datasets/                 Local data (raw/ and processed/ are NOT committed)
├── notebooks/                Exploratory Jupyter notebooks
├── src/visiontrust/          Reusable library code
│   ├── data/                 CIFAR-100 loaders (seeded 40k/5k/5k train/val/calibration split)
│   ├── models/               Model builders (ResNet-18, CIFAR stem)
│   ├── training/             Training loop, checkpoints, metrics CSV
│   ├── uncertainty/          Confidence / uncertainty scores (not implemented)
│   ├── calibration/          Temperature scaling (not implemented)
│   ├── evaluation/           Metrics (not implemented)
│   └── utils/                Seeding, config loading, device selection
├── experiments/              Experiment scripts, grouped by study
│   ├── baseline/             Data inspection and training scripts
│   ├── corruptions/          CIFAR-100-C evaluation (not started)
│   └── uncertainty/          Calibration and cascade gating (not started)
├── tests/                    Automated tests (pytest)
├── results/                  Generated metrics, checkpoints, logs (not committed)
├── plots/                    Generated figures (not committed)
├── research/                 Research questions, literature, methodology, log
└── docs/                     Setup, architecture, roadmap
```

## 8. Installation

**Local machine (Windows, CPU only).** Used for development, unit tests and smoke tests. Verified with Python 3.12.10, PyTorch 2.15.0+cpu and torchvision 0.29.2+cpu in `.venv`:

```powershell
py -3.12 -m venv .venv            # use Python 3.12 explicitly
.\.venv\Scripts\Activate.ps1
pip install torch torchvision     # CPU build; for a local NVIDIA GPU use the command from pytorch.org
pip install -r requirements.txt
pip install -e .
python -m pytest tests -q         # 66 tests, no dataset download needed
```

**Google Colab (GPU).** Used for full training. PyTorch is preinstalled there, so only `pip install -e .` is needed. See [experiments/baseline/README.md](experiments/baseline/README.md) for the exact Colab commands.

More details: [docs/setup.md](docs/setup.md).

## Quick start

```powershell
.\.venv\Scripts\python.exe experiments\baseline\inspect_cifar100_data.py            # download CIFAR-100, show one batch
.\.venv\Scripts\python.exe experiments\baseline\train_resnet18.py --synthetic --epochs 2   # training smoke test
```

## 9. Current Project Status

| Area | Status |
|------|--------|
| Repository structure | ✅ Created |
| Research documentation | ✅ Scope confirmed (2026-12-13); literature review not started |
| Environment setup | ✅ Local CPU environment verified; Colab GPU pending |
| Data loading (CIFAR-100, 40k/5k/5k train/validation/calibration split) | ✅ Implemented, 34 tests |
| Baseline model (ResNet-18, CIFAR stem) | ✅ Implemented, 10 tests |
| Training pipeline | ✅ Implemented, 22 tests (incl. calibration/test isolation); smoke-tested on CPU |
| Full baseline training run | ⏳ Not started |
| Test-set evaluation | ⏳ Not implemented |
| CIFAR-100-C loading and evaluation | ⏳ Not implemented (dataset not downloaded) |
| Calibration (ECE, Brier, temperature scaling) | ⏳ Not implemented |
| Second-stage model | ⏳ Not decided |
| Cascade gating (single-threshold, window-based) | ⏳ Not implemented |
| Results | ❌ None. No experiments have been run |

## 10. Research Integrity

- No results are reported until they are produced by code in this repository and logged in [research/research_log.md](research/research_log.md).
- Each data split has one job: training (40k), checkpoint selection (validation, 5k), temperature and thresholds (calibration, 5k). The test set and CIFAR-100-C are used for final reporting only. No model, temperature or threshold is ever tuned on them.
- No novelty claims are made before the literature review is finished. The gating mechanisms are studied, not invented here.
- Every citation must be checked against the original paper.
