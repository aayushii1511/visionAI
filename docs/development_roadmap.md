# Development Roadmap

From an empty repository to a finished research prototype and paper-style report. Each milestone should be **finished and checked** before the next one starts. Literature work (M1) runs alongside the engineering milestones.

Status key: ✅ done · 🔄 in progress · ⏳ not started

| # | Milestone | Key deliverables | Done when… | Status |
|---|-----------|------------------|------------|--------|
| M0 | **Repository initialisation** | Folder structure, README, research templates, provisional config | All files exist and are reviewed | ✅ |
| M1 | **Literature review** *(ongoing)* | Filled `literature_review.md`, BibTeX file, closest-work comparison, gap & novelty assessment | Research questions refined; novelty assessment written | ⏳ |
| M2 | **Environment setup** | Verified Python/GPU/CUDA/PyTorch, venv, pinned requirements, `docs/setup.md` completed | Smoke tests pass on the GPU | ⏳ |
| M3 | **Utilities & data loading** | Seeding, config loader, logging, paths; CIFAR-10 loader with a fixed train/val split | Tests pass; a batch of images can be loaded and visualised | ⏳ |
| M4 | **Baseline model** | ResNet-18 training script driven by config; checkpoint saving | Reproducible training run logged as an experiment | ⏳ |
| M5 | **Evaluation core** | Classification metrics, ECE, Brier, reliability diagrams, AUROC, risk–coverage, each with unit tests | All metric tests pass; clean-test evaluation of the baseline logged | ⏳ |
| M6 | **Corruption evaluation** | CIFAR-10-C loader; evaluation across all corruptions and severities | Results tables + plots for RQ1 generated from saved logits | ⏳ |
| M7 | **Temperature scaling** | Fit on validation; apply to clean and corrupted test data | Before/after calibration comparison logged | ⏳ |
| M8 | **MC Dropout** | Dropout-enabled model variant; multi-pass inference | Error-detection results logged; architecture change documented | ⏳ |
| M9 | **Deep Ensembles** | *M* models with different seeds; ensemble inference | Error-detection results logged | ⏳ |
| M10 | **Lightweight model** | MobileNetV3 trained with the same recipe; all evaluations repeated | RQ3 comparison tables generated | ⏳ |
| M11 | **Compute benchmarking** | Latency / memory / throughput benchmark script | RQ4 cost-vs-quality plots generated | ⏳ |
| M12 | **Multi-seed runs & statistics** | Repeated runs for the key configurations; mean ± std or confidence intervals | Final tables include spread across seeds | ⏳ |
| M13 | **Optional extension** | e.g. CIFAR-100 / CIFAR-100-C, or an extra method suggested by the literature | Decided after M1 and M12 | ⏳ |
| M14 | **Paper-style report** | Intro, related work, method, results, discussion, limitations, conclusion | Every claim links to a result file; supervisor review | ⏳ |

## Working Habits

- **One change at a time:** add a feature, test it, log it, commit it.
- **Commit often** with clear messages (once Git use is agreed).
- **Log every run** in `research/research_log.md`, including failed ones.
- **Revisit this roadmap** after M1, because the literature review may change the scope.
