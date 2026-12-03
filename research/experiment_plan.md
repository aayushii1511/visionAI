# Experiment Plan

> **Status:** Plan only. No phase has been started.
>
> **Rule:** Success criteria describe *what must be produced and checked*, never *what numbers we expect*. Do not write down predicted results.

Each phase should be logged in [research_log.md](research_log.md) with an experiment ID (e.g. `E02-baseline-resnet18-seed42`).

---

## Phase 1: Environment Verification

| | |
|---|---|
| **Goal** | Confirm the machine can run PyTorch on the GPU reproducibly. |
| **Inputs** | Windows 11 machine, NVIDIA GPU, Python installation. |
| **Outputs** | Verified versions of Python / GPU / driver / CUDA / PyTorch recorded in `docs/setup.md`; virtual environment; pinned `requirements.txt`. |
| **Success criteria** | `torch.cuda.is_available()` returns `True`; a small tensor operation runs on the GPU; `import visiontrust` works; `pytest` runs (even with zero tests). |

## Phase 2: Baseline Training

| | |
|---|---|
| **Goal** | Train one reproducible baseline (ResNet-18 on CIFAR-10, provisional). |
| **Inputs** | CIFAR-10 train split; train/validation split with a fixed seed; `configs/default.yaml`. |
| **Outputs** | Model checkpoint (not committed); training/validation loss and accuracy curves; saved config; log entry. |
| **Success criteria** | Training finishes without errors; validation accuracy is in line with what the literature reports for this setup (check against cited sources, don't guess); re-running with the same seed gives closely matching results. |

## Phase 3: Clean Test Evaluation

| | |
|---|---|
| **Goal** | Measure baseline performance on the clean CIFAR-10 test set. |
| **Inputs** | Phase 2 checkpoint; CIFAR-10 test set. |
| **Outputs** | Accuracy, macro precision/recall/F1, confusion matrix, saved predictions (logits) for later reuse. |
| **Success criteria** | Metrics are computed by tested code; saved logits can reproduce the metrics exactly. |

## Phase 4: Corruption Evaluation

| | |
|---|---|
| **Goal** | Measure how performance changes under each corruption type and severity (RQ1). |
| **Inputs** | Phase 2 checkpoint; CIFAR-10-C. |
| **Outputs** | Table of accuracy and mean confidence per corruption × severity; accuracy-vs-severity plot; saved logits. |
| **Success criteria** | Every corruption type and severity was evaluated; sample counts match the dataset; plots are generated from saved results files, not by hand. |

## Phase 5: Calibration Evaluation

| | |
|---|---|
| **Goal** | Quantify calibration on clean and corrupted data, before and after temperature scaling (RQ1). |
| **Inputs** | Saved logits from Phases 3–4; validation-set logits for fitting the temperature. |
| **Outputs** | ECE and Brier score per condition; reliability diagrams; fitted temperature value. |
| **Success criteria** | ECE/Brier implementations pass unit tests with hand-checked answers; the temperature is fitted on validation data only; bin count is fixed and reported. |

## Phase 6: Uncertainty Methods

| | |
|---|---|
| **Goal** | Add MC Dropout, then Deep Ensembles, one at a time (RQ2). |
| **Inputs** | Baseline setup; dropout-enabled model variant; *M* independently trained models for the ensemble. |
| **Outputs** | Uncertainty scores for every test sample, clean and corrupted, for each method. |
| **Success criteria** | Each method is verified on its own before the next one is added; any architecture changes (e.g. added dropout) are documented and their single-pass accuracy reported. |

## Phase 7: Error Detection

| | |
|---|---|
| **Goal** | Compare how well each uncertainty score separates correct from incorrect predictions (RQ2). |
| **Inputs** | Predictions, correctness labels and uncertainty scores from Phases 3–6. |
| **Outputs** | AUROC (and AURC, provisional) per method × condition; risk–coverage curves. |
| **Success criteria** | AUROC results match a reference implementation (e.g. scikit-learn); results are reported over multiple seeds where compute allows. |

## Phase 8: Compute Efficiency Comparison

| | |
|---|---|
| **Goal** | Measure the cost of each model and method (RQ3, RQ4). |
| **Inputs** | All trained models and methods; a fixed benchmarking protocol. |
| **Outputs** | Parameter count, latency, throughput, peak memory, forward passes; cost-vs-quality plots. |
| **Success criteria** | Timing uses warm-up and GPU synchronisation; each measurement is repeated and its spread reported; hardware/software versions are recorded alongside. |

## Phase 9: Analysis and Interpretation

| | |
|---|---|
| **Goal** | Answer RQ1–RQ4 from the evidence and evaluate the hypotheses in `research_questions.md`. |
| **Inputs** | All results tables and plots; completed literature review. |
| **Outputs** | Paper-style report: introduction, related work, method, results, discussion, limitations, conclusion. |
| **Success criteria** | Every claim points to a specific result file; hypotheses are marked supported / not supported / inconclusive; limitations and threats to validity are discussed; any novelty statement is backed by the literature review. |
