# Architecture

> **Status:** Design intent only. No code is implemented yet.

## 1. Design Principles

1. **Library vs. experiments.** Reusable code (metrics, models, methods) lives in `src/visiontrust/`. Scripts that *run* a specific study live in `experiments/`. Notebooks only explore.
2. **Configuration-driven.** Settings come from YAML files in `configs/`, not from constants in code.
3. **Save predictions, compute metrics later.** Running models is expensive, while computing metrics is cheap. Evaluation scripts save logits/probabilities once, and metrics/plots are computed from the saved files. You can then add a new metric without re-running models.
4. **Simple first.** Plain functions and small modules. Abstractions are added only when duplication actually appears.
5. **No hard-coded paths.** Build paths with `pathlib` from the project root or the config.
6. **Logging, not print.** Library modules use Python's `logging` module.

## 2. Package Layout

```
src/visiontrust/
├── models/        build_model(...) → torch.nn.Module
├── uncertainty/   functions: logits/probabilities → uncertainty scores
├── calibration/   temperature scaling (fit on validation, apply to test)
├── evaluation/    metric functions (pure: arrays in → numbers out)
└── utils/         seeding, config loading, paths, logging, device
```

**Why `src/` layout?** Code in `src/` can't be imported by accident from the project folder. You have to install it (`pip install -e .`). This catches packaging mistakes early and keeps imports consistent between scripts, notebooks and tests.

**Not yet decided:** where dataset loading (CIFAR / CIFAR-10-C) will live. Options are a `visiontrust/data/` subpackage or `visiontrust/utils/`. Decide this when implementing Phase 2.

## 3. Planned Data Flow

```
configs/*.yaml
      │
      ▼
experiments/<study>/<script>.py
      │  loads data, builds model (visiontrust.models)
      │  trains or loads checkpoint
      ▼
saved logits / labels   ──►  results/<experiment_id>/
      │
      ▼
visiontrust.calibration / visiontrust.uncertainty
      │
      ▼
visiontrust.evaluation (metrics)  ──►  results/<experiment_id>/metrics.json
      │
      ▼
plots/<experiment_id>_*.png   +   entry in research/research_log.md
```

## 4. Testing Strategy

- Unit tests for every metric, using small hand-checked examples.
- Cross-check against reference implementations (e.g. scikit-learn) where they exist.
- Smoke tests that run a model forward pass on a tiny fake batch.
