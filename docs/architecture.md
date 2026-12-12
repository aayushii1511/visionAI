# Architecture

> **Status:** The data, model, training and utility code is implemented and tested. Calibration, uncertainty scores, cascade gating and evaluation are **planned** (described below as design intent).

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
├── uncertainty/   logits → confidence / uncertainty scores (MSP, ...)                ⏳ planned
├── calibration/   temperature scaling (fit on calibration split, apply to test)     ⏳ planned
└── evaluation/    metrics: ECE, Brier, coverage, selective risk, AUROC, ...         ⏳ planned
```

Dataset loading lives in its own `visiontrust/data/` subpackage. The CIFAR-100-C loader will be added there. Where the gating rules will live (`uncertainty/`, `evaluation/` or a new `cascade/` subpackage) is **[TO DECIDE]** when they are implemented.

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

**Planned (evaluation and cascades):**

```
checkpoint(s) of stage-1 and stage-2 models
      │  evaluation script
      ▼
saved logits + labels: validation, calibration, clean test, CIFAR-100-C (corruption × severity)
      │
      ├──► calibration: fit T on calibration-split logits (fingerprint checked)
      ├──► gating: choose thresholds on calibration-split logits, freeze, apply to test / CIFAR-100-C
      ▼
metrics (accuracy, ECE, Brier, coverage, selective risk, escalation, cost) ──► results/<experiment_id>/
      │
      ▼
plots/<experiment_id>_*.png   +   entry in research/research_log.md
```

## 4. Testing Strategy

- **Implemented:** 66 unit tests (see `tests/README.md`). They use fake or synthetic data, so no download is needed. They cover the train/validation/calibration split and its fingerprints, model shapes and parameter count, the training loop, checkpoints, resume, seeding, and a check that the training script never touches the calibration or test loaders.
- **Planned:** unit tests for every metric and every gating rule with small hand-checked examples (e.g. known scores → known accept / escalate / abstain counts), cross-checked against reference implementations (e.g. scikit-learn) where they exist.
