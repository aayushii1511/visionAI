# VisionTrust AI

**Working title:** *Compute-Aware Uncertainty Estimation for Reliable Image Classification Under Distribution Shift*

> **Status: Project initialisation.** The repository structure and research documentation exist. No models, training code, uncertainty methods or experimental results have been implemented yet. Nothing in this repository should be read as a finding.

---

## 1. Overview

VisionTrust AI is an academic research project. It asks whether **uncertainty estimation** can help us tell when an image classifier's prediction is unreliable, especially when the input images are **corrupted or shifted** away from the training distribution.

The project is meant to be a systematic empirical study of how these quantities relate:

1. Classification accuracy
2. Prediction confidence
3. Uncertainty estimation
4. Model calibration
5. Error detection
6. Computational efficiency

## 2. Research Motivation

Deep image classifiers often report high confidence even when they are wrong. This gets worse when test images differ from the training images, for example through noise, blur, weather effects or compression artefacts. If a system relies on such a model, it needs some signal for *when not to trust a prediction*.

Several techniques try to produce that signal, but they differ greatly in computational cost. Temperature scaling, for example, adds almost nothing at inference time. Monte Carlo Dropout and Deep Ensembles need several forward passes or several models. Lightweight models are attractive for deployment, but it is not obvious how good their uncertainty estimates are. This project looks at the **quality vs. cost trade-off** of uncertainty estimation.

## 3. Problem Statement

Given an image classifier evaluated on clean and corrupted images:

- How much do accuracy, confidence and calibration degrade as corruption severity increases?
- Which uncertainty estimates best separate correct predictions from incorrect ones?
- How do those answers change between lightweight and larger architectures, and what does each method cost in time and memory?

> **Novelty has not been established.** A literature review is in progress (see [research/literature_review.md](research/literature_review.md)). Closely related benchmarking work already exists, and any contribution claim must wait until that review is done.

## 4. Preliminary Research Questions

| ID | Question |
|----|----------|
| RQ1 | How does image corruption affect the predictive confidence and calibration of deep learning image classifiers? |
| RQ2 | Which uncertainty estimation techniques are most effective at identifying incorrect predictions under distribution shift? |
| RQ3 | How do lightweight models compare with larger models in terms of accuracy, uncertainty quality, and computational efficiency? |
| RQ4 | What trade-offs exist between computational cost and reliable uncertainty estimation? |

These questions are preliminary. See [research/research_questions.md](research/research_questions.md).

## 5. Initial Experimental Direction (provisional)

| Component | Candidates |
|-----------|------------|
| Datasets | CIFAR-10, CIFAR-100, CIFAR-10-C |
| Models | ResNet-18, MobileNetV3, other lightweight architectures if justified |
| Uncertainty / calibration | Maximum Softmax Probability (MSP), Temperature Scaling, Monte Carlo Dropout, Deep Ensembles |

### Evaluation metrics

- **Classification:** Accuracy, Precision, Recall, F1-score
- **Calibration:** Expected Calibration Error (ECE), Brier Score
- **Error detection:** AUROC (correct vs. incorrect predictions), Risk–Coverage curves
- **Efficiency:** Inference time, memory consumption

## 6. Planned Workflow

1. Verify environment (Python, GPU, CUDA, PyTorch)
2. Train a reproducible baseline on clean CIFAR-10
3. Evaluate on the clean test set
4. Evaluate on CIFAR-10-C (all corruption types and severities)
5. Measure calibration
6. Add uncertainty methods one at a time
7. Evaluate error detection
8. Compare computational cost
9. Analyse results and write up a paper-style report

The detailed plan is in [research/experiment_plan.md](research/experiment_plan.md) and the milestones are in [docs/development_roadmap.md](docs/development_roadmap.md).

## 7. Repository Structure

```
.
├── README.md                 Project overview (this file)
├── requirements.txt          Python dependencies (PyTorch pending GPU check)
├── pyproject.toml            Package metadata so `visiontrust` is importable
├── .gitignore                Files Git should never track
├── .env.example              Template for local environment variables
├── configs/                  YAML experiment configurations
├── datasets/                 Local data (raw/ and processed/ are NOT committed)
├── notebooks/                Exploratory Jupyter notebooks
├── src/visiontrust/          Reusable library code
│   ├── models/               Model definitions / builders
│   ├── uncertainty/          Uncertainty estimation methods
│   ├── calibration/          Calibration methods (e.g. temperature scaling)
│   ├── evaluation/           Metrics (accuracy, ECE, AUROC, ...)
│   └── utils/                Seeding, logging, config loading, paths
├── experiments/              Experiment scripts, grouped by study
│   ├── baseline/
│   ├── corruptions/
│   └── uncertainty/
├── tests/                    Automated tests (pytest)
├── results/                  Generated metrics/tables (not committed)
├── plots/                    Generated figures (not committed)
├── research/                 Research questions, literature, methodology, log
└── docs/                     Setup, architecture, roadmap
```

## 8. Installation

> **Pending.** The Python version, GPU model, NVIDIA driver and CUDA version have not been checked yet, so no install commands are final.

Planned steps (see [docs/setup.md](docs/setup.md)):

1. Check the Python installation. *(pending)*
2. Check the GPU and driver with `nvidia-smi`. *(pending)*
3. Create a virtual environment. *(pending)*
4. Install the PyTorch build that matches the verified CUDA version. *(pending)*
5. Install the remaining dependencies: `pip install -r requirements.txt`. *(pending)*
6. Install this package in editable mode: `pip install -e .`. *(pending)*

## 9. Current Project Status

| Area | Status |
|------|--------|
| Repository structure | ✅ Created |
| Research documentation | ✅ Initial drafts / templates |
| Environment setup | ⏳ Not started |
| Literature review | ⏳ Not started |
| Data loading | ⏳ Not implemented |
| Baseline model | ⏳ Not implemented |
| Corruption evaluation | ⏳ Not implemented |
| Calibration / uncertainty methods | ⏳ Not implemented |
| Results | ❌ None. No experiments have been run |

## 10. Research Integrity

- No results are reported until they are produced by code in this repository and logged in [research/research_log.md](research/research_log.md).
- No novelty claims are made before the literature review is finished.
- Every citation must be checked against the original paper.
