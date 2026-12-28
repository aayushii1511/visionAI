# Architecture

> **Status:** The library and experiment scripts described here are implemented.

## 1. Design Principles

1. **Library vs. experiments.** Reusable code (data, models, training, metrics, methods) lives in `src/visiontrust/`. Scripts that *run* a specific study live in `experiments/`. Notebooks only explore.
2. **Configuration-driven.** Settings come from YAML files in `configs/`, not from constants in code. Each run saves the config it used.
3. **Save predictions, compute metrics later.** Running models is expensive, while computing metrics is cheap. Evaluation scripts save logits once, and metrics, calibration and **cascade gating** are computed from the saved files. A new metric, threshold or gating rule can then be tried without re-running any model.
4. **Simple first.** Plain functions and small modules. Abstractions are added only when duplication actually appears.
5. **No hard-coded paths.** Paths come from the config (relative to the project root) or from command-line options (`--data-dir`, `--output-dir`).
6. **Logging, not print.** Library modules use Python's `logging` module. Scripts configure the logging.

## 2. Package Layout

```
src/visiontrust/
├── data/          get_cifar100_dataloaders(...) → .train / .val / .calibration / .test ✅
├── models/        build_model(...), build_resnet18(...) → torch.nn.Module (logits)  ✅
├── training/      train_one_epoch, evaluate, fit, checkpoints, metrics CSV           ✅
├── utils/         set_seed, load_config, resolve_device                             ✅
├── uncertainty/   logits → softmax probabilities and MSP                            ✅
├── calibration/   temperature scaling (fit on calibration split, apply to test)     ✅
├── cascade/       single-threshold and window gates                                 ✅
└── evaluation/    inference, ECE, Brier, AUROC, AURC, bootstrap intervals           ✅
```

Dataset loading lives in its own `visiontrust/data/` subpackage. That includes the CIFAR-100-C loader (`corruptions.py`).

**Why `src/` layout?** Code in `src/` can't be imported by accident from the project folder. You have to install it (`pip install -e .`). This catches packaging mistakes early and keeps imports consistent between scripts, notebooks and tests.

## 3. Data Flow

**Implemented (training):**

```
configs/default.yaml
      │
      ▼
experiments/baseline/train_resnet18.py
      │  visiontrust.data      → train / val loaders (calibration and test loaders not used)
      │  visiontrust.models    → ResNet-18 (CIFAR stem)
      │  visiontrust.training  → fit(): train, validate, checkpoint
      ▼
results/<experiment.name>_seed<seed>/
      config.yaml · train.log · metrics.csv · checkpoints/{last,best}.pt
```

**Evaluation and cascades:**

```
checkpoints of stage-1 and stage-2 models
      │
      ▼
experiments/cascade/run_gating.py          choose thresholds on the calibration split, check on validation
      ▼
experiments/corruptions/run_test_evaluation.py   apply frozen gates to clean test and CIFAR-100-C
      ▼
analyze_gating.py · summarize_secondary.py · figures/make_figures.py
      ▼
docs/results/ · docs/figures/ · docs/report.md
```

## 4. Testing Strategy

Unit tests (see `tests/README.md`) use fake or synthetic data, so no download is needed. They cover the data split and its fingerprints, the model, training and resume, the metrics, temperature scaling, the gating rules and the CIFAR-100-C loader.
