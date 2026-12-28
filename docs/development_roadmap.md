# Development Roadmap

From the repository set-up to a finished research prototype and paper-style report for *Evaluating Uncertainty-Based Cascaded Image Classification Under Corruption Shift*. Each milestone should be **finished and checked** before the next one starts. Literature work (M1) runs alongside the engineering milestones.

> **Historical planning document.** The table below shows the plan as written before the experiments, and its status column was not kept up to date. For what was actually done, see [report.md](report.md).

Status key: ✅ done · 🔄 in progress / partly done · ⏳ not started

| # | Milestone | Key deliverables | Done when… | Status |
|---|-----------|------------------|------------|--------|
| M0 | **Repository initialisation** | Folder structure, README, research templates, config | All files exist and are reviewed | ✅ |
| M1 | **Literature review** *(ongoing)* | Filled `literature_review.md`, BibTeX file, **the work being replicated identified**, closest-work comparison | Gating rules and "escalation aim" defined from the sources; extension described honestly | ⏳ |
| M2 | **Environment setup** | Verified local and Colab environments, venv, pinned requirements, `docs/setup.md` | Tests pass locally ✅ and on a Colab GPU ⏳; requirements pinned ⏳ | 🔄 |
| M3 | **Utilities & data loading** | Seeding, config loader, device selection; CIFAR-100 loader with a fixed 40k/5k/5k train/validation/calibration split | Tests pass ✅; a real batch loads with the expected shapes ✅; a batch is visualised ⏳ (path/logging helpers deferred, not needed so far) | 🔄 |
| M4 | **Baseline model & training** | ResNet-18 (CIFAR stem); training script driven by config; checkpoint saving and resume | Code and tests ✅; **a full reproducible training run logged as an experiment** ⏳ | 🔄 |
| M5 | **Evaluation core** | Saved logits; accuracy, ECE, Brier, reliability diagrams, AUROC, coverage / selective risk, each with unit tests | All metric tests pass; clean-test evaluation of the baseline logged | ⏳ |
| M6 | **Corruption evaluation** | CIFAR-100-C download and loader; evaluation over all corruptions and severities | Results tables and plots for RQ1 generated from saved logits | ⏳ |
| M7 | **Temperature scaling** | Fit *T* on the calibration split; apply to clean and corrupted test data | Before/after calibration comparison logged (on test data, not the calibration split) | ⏳ |
| M8 | **Second-stage model** | Architecture chosen; trained with the same recipe and split | Checkpoint and saved logits; deviations documented | ⏳ |
| M9 | **Cascade gating** | Single-threshold and window-based gating (accept / escalate / abstain) from saved logits; thresholds chosen on the calibration split | Gating code unit-tested; RQ3/RQ4 tables and risk–coverage plots generated | ⏳ |
| M10 | **Compute benchmarking** | Latency / memory / throughput benchmark script; expected cascade cost | Cost-vs-risk plots generated | ⏳ |
| M11 | **Multi-seed runs & statistics** | Repeated runs for key configurations; mean ± std or confidence intervals | Final tables include spread across seeds | ⏳ |
| M12 | **Optional extensions** | e.g. MC Dropout or ensembles as gating scores, extra confidence scores | Decided after M1 and M11 | ⏳ |
| M13 | **Paper-style report** | Intro, related work, method, results, discussion, limitations, conclusion | Every claim links to a result file; supervisor review | ⏳ |

## Working Habits

- **One change at a time:** add a feature, test it, log it, commit it.
- **Commit often** with clear messages. Start full training runs only from a clean, pushed commit, so the logged commit hash identifies the exact code.
- **Log every run** in `research/research_log.md`, including failed ones.
- **Revisit this roadmap** after M1, because the literature review may change the scope.
