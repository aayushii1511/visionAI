# Experiment Plan

> **Historical planning document.** This is the plan as written before training; its status fields were not kept up to date. For what was actually done, see [the report](../docs/report.md) and [research_log.md](research_log.md).
>
> **Rule:** Success criteria describe *what must be produced and checked*, never *what numbers we expect*. Do not write down predicted results.

**Project:** *Evaluating Uncertainty-Based Cascaded Image Classification Under Corruption Shift.* The methods and definitions are in [methodology.md](methodology.md).

Each phase should be logged in [research_log.md](research_log.md) with an experiment ID (e.g. `E01-baseline-resnet18-seed42`).

## Overview

```
Phase 2  train ResNet-18 on CIFAR-100 ──► checkpoint
Phase 3  save logits: validation, calibration, clean test
Phase 4  save logits: CIFAR-100-C (every corruption × severity)
Phase 5  calibration: ECE / Brier, temperature scaling (fit on the calibration split)
Phase 6  train the second-stage model (same recipe), save its logits
Phase 7  cascade gating from saved logits: single-threshold vs. window-based
Phase 8  cost measurement
Phase 9  analysis and report
```

The gating rules are evaluated **offline from saved logits**. This means no model has to be re-run to try a new threshold or a new rule.

**Data splits (methodology §4):** every phase uses the same split of the 50,000 CIFAR-100 training images. Each split has one job:

| Split | Size | Fingerprint | Job |
|-------|------|-------------|-----|
| Train | 40,000 | `78ce313d80205269` | gradient-based training |
| Validation | 5,000 | `54dfa5a1851a7a2a` | best-checkpoint selection |
| Calibration | 5,000 | `422688e1127aead3` | temperature scaling and gate thresholds |
| Test | 10,000 (official) | — | final reporting only |

Every script that uses a split checks its fingerprint.

---

## Phase 1: Environment Verification

| | |
|---|---|
| **Goal** | Confirm that the code runs reproducibly on the local CPU and on a Colab GPU. |
| **Inputs** | Windows laptop (CPU only); Google Colab GPU runtime. |
| **Outputs** | Verified versions in `docs/setup.md`; `.venv`; 51 passing unit tests. |
| **Success criteria** | Local: `import visiontrust` works and `pytest` passes. ✅ Done. Colab: `torch.cuda.is_available()` is `True`, the tests pass, the training log shows `Device: cuda` and the split fingerprints validation `54dfa5a1851a7a2a` / calibration `422688e1127aead3`. ⏳ Pending. |

## Phase 2: Baseline Training (ResNet-18, CIFAR-100)

| | |
|---|---|
| **Goal** | Train the first-stage baseline reproducibly. |
| **Inputs** | CIFAR-100 train split (40k) and validation split (5k); `configs/default.yaml` (100 epochs, batch 128, SGD 0.1 / 0.9 / 5e-4, cosine, seed 42, deterministic). |
| **Outputs** | `results/<run>/`: `config.yaml` (with both split fingerprints), `metrics.csv`, `train.log`, `checkpoints/last.pt`, `checkpoints/best.pt`; a research-log entry with the git commit and GPU. |
| **Success criteria** | Training finishes without errors; the logged fingerprints are validation `54dfa5a1851a7a2a` and calibration `422688e1127aead3`; neither the calibration split nor the test set is used; `best.pt` is chosen by validation accuracy; training and validation curves are plotted from `metrics.csv`; validation accuracy is compared with values *reported in the literature* for a comparable setup, keeping in mind that only 40k images are used for training (check the cited sources, don't guess). |
| **Status** | Code implemented and smoke-tested. Full run ⏳ not started. |

## Phase 3: Clean Evaluation and Saved Logits

| | |
|---|---|
| **Goal** | Measure baseline performance on the clean CIFAR-100 test set and save logits for all later phases. |
| **Inputs** | The Phase 2 `best.pt` checkpoint; the validation, calibration and test sets. |
| **Outputs** | Saved logits and labels for validation, calibration and test; test accuracy, macro P/R/F1, mean confidence; confusion matrix. |
| **Success criteria** | Metrics come from tested code; recomputing the metrics from the saved logits reproduces them exactly; the test set is evaluated once, after all choices are fixed. |

## Phase 4: CIFAR-100-C Evaluation

| | |
|---|---|
| **Goal** | Measure how accuracy and confidence change under each corruption type and severity (RQ1). |
| **Inputs** | The Phase 2 checkpoint; CIFAR-100-C (manual download, see `datasets/README.md`). |
| **Outputs** | Saved logits for every corruption × severity; a table of accuracy and mean confidence; accuracy-vs-severity plot. |
| **Success criteria** | The CIFAR-100-C loader is unit-tested; every corruption and severity is evaluated; sample counts and labels match the dataset; plots are generated from saved files. |

## Phase 5: Calibration

| | |
|---|---|
| **Goal** | Quantify calibration on clean and corrupted data, before and after temperature scaling (RQ1). |
| **Inputs** | Saved logits from Phases 3–4; **calibration-split** logits for fitting *T*. |
| **Outputs** | ECE (bin count fixed in advance; 15 provisional) and Brier score per condition; reliability diagrams; the fitted temperature. |
| **Success criteria** | ECE and Brier implementations pass unit tests with hand-checked answers; *T* is fitted on the calibration split only (fingerprint checked); calibration is **reported on the test set and CIFAR-100-C only**, never on the calibration split used to fit *T* (methodology §4.1). |

## Phase 6: Second-Stage Model

| | |
|---|---|
| **Goal** | Provide the model that escalated images are sent to. |
| **Inputs** | Architecture **[TO DECIDE]** (methodology §2); the same training recipe and data split. |
| **Outputs** | Checkpoint; saved logits (validation, calibration, test, CIFAR-100-C); parameter count. |
| **Success criteria** | Trained with the same recipe and split (same validation and calibration fingerprints); any deviation is documented. |

## Phase 7: Cascade Gating: Single-Threshold vs. Window-Based

| | |
|---|---|
| **Goal** | Compare the two gating rules on clean and corrupted data (RQ3, RQ4). |
| **Rules** | **Single-threshold:** *s* ≥ τ → accept, otherwise escalate. **Window-based:** *s* ≥ τ_high → accept; τ_low ≤ *s* < τ_high → escalate; *s* < τ_low → abstain. *s* = MSP or temperature-scaled MSP. (Working definitions; see methodology §6.) |
| **Inputs** | Saved logits of both stages; the threshold-selection criterion, fixed in advance. |
| **Procedure** | 1. Choose thresholds on the clean **calibration split** only. 2. Freeze them. 3. Apply them unchanged to the clean test set and to every CIFAR-100-C corruption × severity. |
| **Outputs** | Per rule and condition: accuracy, coverage, selective risk, escalation rate, abstention rate, escalation aim (once defined), expected cost per image; risk–coverage curves. |
| **Success criteria** | Gating code is unit-tested on hand-made examples (e.g. known scores → known accept/escalate/abstain counts); thresholds are never tuned on test or corrupted data; both rules are compared at matched coverage or matched cost, so the comparison is fair. |

## Phase 8: Computational Cost

| | |
|---|---|
| **Goal** | Measure the cost of each model and of each cascade rule (RQ3). |
| **Inputs** | Both trained models; a fixed benchmarking protocol (methodology §8). |
| **Outputs** | Parameter counts, latency, throughput, peak memory; expected cascade cost per image; cost-vs-risk plots. |
| **Success criteria** | Timing uses warm-up and GPU synchronisation; measurements are repeated and their spread reported; hardware and software versions are recorded. |

## Phase 9: Analysis and Report

| | |
|---|---|
| **Goal** | Answer RQ1–RQ4 from the evidence and evaluate the hypotheses in `research_questions.md`. |
| **Inputs** | All result tables and plots; the completed literature review. |
| **Outputs** | Paper-style report: introduction, related work, method, results, discussion, limitations, conclusion. |
| **Success criteria** | Every claim points to a specific result file; hypotheses are marked supported / not supported / inconclusive; limitations (including the smaller 40k training set and the single seed) are discussed; the work is presented as replication and extension, and any extension claim is backed by the literature review. |

## Optional Extensions (only if time and compute allow)

- More seeds for key configurations (methodology §9).
- MC Dropout or Deep Ensembles as alternative gating scores (they change cost and, for MC Dropout, the model).
- Further confidence scores (entropy, margin) if justified by the literature.
