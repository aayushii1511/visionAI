# Research Log

A running record of experiments and decisions, newest entry at the **top**. Write entries *during or right after* the work, not from memory days later.

**Experiment ID format:** `E<number>-<short-name>-<seed>`, e.g. `E02-baseline-resnet18-seed42`.
Non-experiment entries (decisions, setup, reading) can use `NOTE-<number>`.

---

## Template (copy this block for each new entry)

```markdown
### <Experiment ID>: <short title>

- **Date:** YYYY-MM-DD
- **Experiment ID:**
- **Objective:** What question is this run trying to answer?
- **Configuration:** Config file path + any overrides (seed, epochs, lr, ...). Git commit hash if available.
- **Dataset and model:** e.g. CIFAR-100 (train 40k / val 5k `54dfa5a1851a7a2a` / calib 5k `422688e1127aead3`), ResNet-18 (CIFAR stem), from scratch
- **Environment:** GPU, PyTorch version (only if it differs from the last entry)
- **Results:** Key numbers + path to the results folder. Only numbers produced by code.
- **Checkpoint integrity:** SHA-256 of `best.pt`: `0e066ef673b2eeeee05dcaf556bf6442fe8636da6912a6d29174a9b60dd4e738`. Verified identical backup: `MyDrive/visiontrust/frozen/E01/best.pt`.
- **Observations:** What you noticed; anything surprising.
- **Problems:** Bugs, crashes, doubts about correctness.
- **Next steps:** What to do next, and why.
```

---

## Entries

### E10: Gating with temperature-scaled confidence

- **Date:** 2026-12-28
- **Experiment ID:** E10-temperature-gating
- **Objective:** Run the secondary analysis of methodology 9.1: does temperature-scaled MSP change window versus single threshold?
- **Configuration:** `experiments/corruptions/run_temperature_gating.py`; saved E04/E05 logits for both pairs; 1,000 bootstrap resamples, seed 2026. No models were run.
- **Git commit / environment:** 2b57d69; Windows laptop CPU.
- **Results:** T = 1.1455, 1.1371 (pair A) and 1.1406, 1.1753 (pair B). Every difference moved by less than 0.2 points; the same intervals include zero as without scaling. Values in `docs/results/temperature_pair_a.json` and `temperature_pair_b.json`.
- **Observations:** The script's check that the unscaled values equal the E05 analysis passed for both pairs. A likely reason for the small effect is that temperatures near 1.15 change the confidence ranking little; this was not tested.
- **Problems:** Run after the unscaled results were seen.
- **Next steps:** Related-work search before any extension.

### E09: Secondary results for both pairs

- **Date:** 2026-12-28
- **Experiment ID:** E09-secondary (summary of saved E05 and E05_pair_b outputs; no new model runs)
- **Objective:** Report the secondary measures listed in methodology 9.1.
- **Configuration:** `experiments/corruptions/summarize_secondary.py`; results in `docs/results/secondary_pair_a.json` and `secondary_pair_b.json`.
- **Git commit:** 3a7fe25.
- **Results:** Temperature scaling lowered ECE at every severity with little change in error-detection AUROC. Averaging both models had the best ECE, Brier and AURC at every severity; it also had the best AUROC except in pair B at severities 0 and 4, where one single model was slightly higher. Reverse order: window ahead on clean, about level at severity 1, behind from severity 2. Extra corruptions: window ahead at severity 1, behind from severity 2.
- **Observations:** No intervals were computed for reverse order or the extra corruptions.
- **Problems:** Gating with temperature-scaled confidence, planned in 9.1, was not run.
- **Next steps:** Report and README.

### E08: Replication with the second model pair

- **Date:** 2026-12-28
- **Experiment ID:** E08-pair-b (JSON files inside carry the pair A experiment IDs)
- **Objective:** Test the predictions of methodology 9.2.
- **Configuration:** E04 and E05 scripts with stage 1 = seed 44, stage 2 = seed 45; outputs in `E04_pair_b` and `E05_pair_b`.
- **Git commit:** d4b0676 (predictions committed before the run).
- **Results:** window minus single threshold, selective-risk points [95% interval].

| Severity | Frozen thresholds | Equal use 20% | Equal use 30% |
|---|---|---|---|
| 0 | -0.90 [-1.25, -0.55] | -0.86 [-1.19, -0.50] | -0.17 [-0.40, +0.03] |
| 1 | +0.05 [-0.08, +0.20] | -0.88 [-1.00, -0.76] | -0.33 [-0.40, -0.25] |
| 2 | +0.55 [+0.42, +0.70] | -0.80 [-0.90, -0.70] | -0.32 [-0.41, -0.26] |
| 3 | +0.76 [+0.62, +0.90] | -0.67 [-0.75, -0.56] | -0.29 [-0.38, -0.21] |
| 4 | +0.82 [+0.69, +0.96] | -0.54 [-0.63, -0.45] | -0.27 [-0.34, -0.19] |
| 5 | +1.07 [+0.95, +1.20] | -0.34 [-0.42, -0.26] | -0.21 [-0.29, -0.15] |

  Model-2 use with frozen thresholds, window / single: 21/20, 26/31, 29/37, 30/40, 32/44, 34/49 %.
- **Observations:** 16 of 17 predictions replicated. The exception is frozen thresholds at severity 1, where the difference has the predicted sign but its interval includes zero.
- **Problems:** Same test images, architecture and dataset as pair A. The equal-use settings need a batch of unlabeled images from the current condition.
- **Next steps:** Figures, then the report.

### E07: Fourth ResNet-18 (seed 45)

- **Date:** 2026-12-28
- **Experiment ID:** E07-resnet18-seed45
- **Objective:** Second stage of the replication pair (methodology 9.2).
- **Configuration:** `experiments/baseline/train_resnet18.py --seed 45`; same recipe and data split as E01.
- **Git commit / environment:** Google Colab GPU; details in the run's `train.log`.
- **Results:** best validation accuracy 75.34% (epoch 85).
- **Checkpoint:** `best.pt` SHA-256 `49f226adaeacfaffbea71eb0a91414328ad31ac78f302d65d6365350995e6e77`; copy on the laptop. No Drive copy.
- **Next steps:** Evaluate pair B (seeds 44, 45).

### E06: Third ResNet-18 (seed 44)

- **Date:** 2026-12-27
- **Experiment ID:** E06-resnet18-seed44
- **Objective:** Another model, to test whether the gating result depends on the first pair.
- **Configuration:** `experiments/baseline/train_resnet18.py --seed 44`; same recipe and data split as E01 and E03.
- **Splits:** validation `54dfa5a1851a7a2a`, calibration `422688e1127aead3`.
- **Git commit / environment:** 6aa7cd8; Google Colab Tesla T4, torch 2.14.1+cu130, Python 3.13.18.
- **Results:** best validation accuracy 75.16% (epoch 95); final epoch 74.86% validation, 99.97% train.
- **Checkpoint:** `best.pt` SHA-256 `703c315fb7e3f3d0d6881b276e13f0c92a486ac39d217cbd70ae9ff658bc948b`; copy on the laptop (checksum verified). No Drive copy.
- **Observations:** Train-validation gap similar to E01 and E03.
- **Next steps:** Fix the analysis plan for additional pairs before evaluating them on the test set.

### E05-analysis: Window versus single threshold

- **Date:** 2026-12-27
- **Experiment ID:** E05-analysis
- **Objective:** Planned intervals, and an exploratory comparison at equal model-2 use.
- **Configuration:** `experiments/corruptions/analyze_gating.py`; saved E05 logits; 80% coverage; 1,000 paired resamples, seed 2026.
- **Data:** test set (severity 0) and the 15 standard corruptions.
- **Git commit:** 6aa7cd8.
- **Results:** window minus single threshold, selective-risk points [95% interval]; negative favours the window.

| Severity | Planned (frozen thresholds) | Same cost 20% (exploratory) | Same cost 30% (exploratory) |
|---|---|---|---|
| 0 | -1.11 [-1.40, -0.71] | -1.09 [-1.39, -0.69] | -0.11 [-0.36, +0.08] |
| 1 | +0.15 [+0.02, +0.28] | -0.78 [-0.89, -0.67] | -0.29 [-0.36, -0.21] |
| 2 | +0.51 [+0.39, +0.64] | -0.75 [-0.87, -0.67] | -0.33 [-0.40, -0.24] |
| 3 | +0.72 [+0.58, +0.85] | -0.64 [-0.74, -0.54] | -0.27 [-0.34, -0.19] |
| 4 | +0.88 [+0.76, +1.02] | -0.59 [-0.68, -0.48] | -0.25 [-0.32, -0.16] |
| 5 | +0.86 [+0.74, +0.98] | -0.39 [-0.47, -0.30] | -0.19 [-0.26, -0.12] |

- **Observations:** With frozen thresholds the window gate is better on clean images and worse on corrupted ones, where it also sends fewer images to model 2 (35% against 51% at severity 5). With equal model-2 use it is better on corrupted images at both levels tested.
- **Problems:** The same-cost analysis was chosen after seeing the E05 table, and it resets thresholds from a batch of unlabeled images of the same condition. Intervals cover image sampling only. One pair of models.
- **Next steps:** Repeat with more model pairs.

### E05: Clean test and CIFAR-100-C

- **Date:** 2026-12-27
- **Experiment ID:** E05-test-evaluation
- **Objective:** Planned comparison of methodology section 9.1.
- **Configuration:** `experiments/corruptions/run_test_evaluation.py`; E01 then E03; gates from calibration, frozen.
- **Data:** official test set and CIFAR-100-C (19 corruptions x 5 severities); tables average the 15 standard ones.
- **Git commit:** 2067d8e (plan committed before the results).
- **Results:** selective risk (%) at matched 80% coverage, and share of images sent to model 2.

| Severity | Model 1 accuracy | Stage 1 only | Single | Window | Both | Model 2 use: single | Model 2 use: window |
|---|---|---|---|---|---|---|---|
| 0 | 75.1 | 14.24 | 13.71 | 12.60 | 12.44 | 19.9 | 19.7 |
| 1 | 62.2 | 28.47 | 26.77 | 26.92 | 25.97 | 31.5 | 26.1 |
| 2 | 54.2 | 37.46 | 35.37 | 35.88 | 34.62 | 37.9 | 29.1 |
| 3 | 47.7 | 44.81 | 42.76 | 43.48 | 42.18 | 42.2 | 31.1 |
| 4 | 41.0 | 52.70 | 50.63 | 51.51 | 50.16 | 45.9 | 32.7 |
| 5 | 31.5 | 63.62 | 61.89 | 62.75 | 61.55 | 50.9 | 34.7 |

- **Observations:** Window is ahead on clean images; single threshold is ahead at severities 1-5 but uses model 2 more often, so the comparison is not at equal cost there.
- **Problems:** The plan assumed frozen thresholds would keep costs equal under corruption. They do not. No intervals yet. One pair of models.
- **Next steps:** `analyze_gating.py`: planned intervals, plus an exploratory same-cost comparison decided after seeing this table.

### E04-bootstrap: Matched coverage and uncertainty

- **Date:** 2026-12-27
- **Experiment ID:** E04-bootstrap
- **Objective:** Check whether the E04 differences survive equal coverage and resampling of the images.
- **Configuration:** `experiments/cascade/bootstrap_gating.py`; saved E04 logits; 80% coverage; paired bootstrap, 10,000 resamples, seed 2026; 95% percentile intervals.
- **Data:** validation split (5,000); gates from the calibration split. Test set not used.
- **Git commit:** 5d336ce.
- **Results (selective risk):** stage 1 only 14.38%; single threshold 13.85%; window 12.95%; always both 12.73%.

| Difference | Points | 95% interval |
|------------|--------|--------------|
| Window minus single threshold | -0.90 | -1.33 to -0.42 |
| Window minus always both | +0.23 | -0.15 to +0.62 |
| Single threshold minus stage 1 only | -0.53 | -0.98 to -0.15 |

- **Observations:** On these images the window gate made fewer errors than the single threshold at the same compute cost. No clear difference from always running both models (this does not show they are equal).
- **Problems:** Intervals cover only the sampling of validation images, not threshold choice or model training. One pair of models. Validation split also selected the best epochs.
- **Next steps:** Test whether the result holds under CIFAR-100-C corruptions and with more seeds.

### E04: First gating comparison (development preview)

- **Date:** 2026-12-23
- **Experiment ID:** E04-gating-validation
- **Objective:** Compare the two gates at about 80% coverage and 20% escalation.
- **Configuration:** `experiments/cascade/run_gating.py`; stage 1 = E01 (seed 42), stage 2 = E03 (seed 43), averaged softmax, MSP without temperature scaling.
- **Data:** thresholds fitted on the calibration split (5,000), results reported on the validation split (5,000). Test set not used.
- **Git commit / environment:** f306f44; Windows laptop CPU, Python 3.12.10, torch 2.15.0+cpu. An unrelated README had an uncommitted edit.
- **Checkpoint SHA-256:** 0e066ef6... (E01), d558cd63... (E03).
- **Results:**

| Method | Coverage | Selective risk | Escalation | Models per image |
|--------|----------|----------------|------------|------------------|
| Stage 1 only | 80.22% | 14.49% | 0% | 1.00 |
| Single threshold | 81.32% | 14.36% | 19.78% | 1.20 |
| Window | 80.68% | 13.21% | 19.90% | 1.20 |
| Always both | 81.56% | 13.34% | 100% | 2.00 |

  Full-coverage accuracy: model 1 75.60%, model 2 75.38%, average 77.18%.
- **Observations:** In this run the window gate had lower selective risk than the single threshold at the same compute cost, and was close to always running both models.
- **Problems:** No uncertainty estimate yet, so the differences may be noise. Coverage differs between methods by up to 1.3 points because thresholds come from another split. The validation split also selected each model's best epoch. One pair of models.
- **Next steps:** Paired bootstrap intervals and risk at exactly matched coverage, using the saved logits.

### NOTE-005: Gating rules fixed

- **Date:** 2026-12-23
- **Experiment ID:** NOTE-005
- **Objective:** Fix the two gating rules before any test-set or corruption results.
- **Decision:** Both gates escalate then accept or abstain (methodology section 6); they differ only in which images are escalated. 80% coverage and 20% escalation, chosen on the calibration split.
- **Results:** None.
- **Observations:** Previously only the window gate could abstain, so the planned matched-coverage comparison was impossible.
- **Problems:** `literature_review.md` is still empty.
- **Next steps:** Save both models' logits, fit the gates on the calibration split.

### E03-baseline-resnet18-seed43: Second cascade member

- **Date:** 2026-12-23
- **Experiment ID:** E03-baseline-resnet18-seed43
- **Objective:** Train the second ResNet-18 for the two-member cascade (NOTE-004).
- **Configuration:** `configs/default.yaml` with `--seed 43`, split_seed 42. Git commit `70e2a19`.
- **Dataset and model:** CIFAR-100, same splits as E01 (validation `54dfa5a1851a7a2a`, calibration `422688e1127aead3`). CIFAR ResNet-18 from scratch.
- **Environment:** Google Colab, Tesla T4, PyTorch 2.14.1+cu130, Python 3.13.18.
- **Results:** 100 epochs, not resumed. Best validation accuracy **75.38% at epoch 97** (train 99.97%). Epoch 100: train 99.99%, validation 75.20%. `best.pt` SHA-256 `d558cd631fd48abc06aac695fed911887faa6d039766fd1cb65243ca58077907`. The recovered `best.pt` reproduced 3769/5000 on the laptop CPU.
- **Observations:** Large train-validation gap, as in E01. Test set not used.
- **Problems:** Google Drive ran out of storage, leaving both checkpoint files in the Drive run folder truncated. Intact epoch-97 and epoch-100 checkpoints were recovered from the Colab Drive cache before the runtime ended; no retraining. Verified copy kept on the laptop: `C:\visiontrust_backup\E03\`.
- **Next steps:** Free Drive space and restore the checkpoint there; make checkpoint saving safe against a full Drive; implement the two-member cascade.

### NOTE-004: Second-stage model and fixed split seed

- **Date:** 2026-12-23
- **Experiment ID:** NOTE-004
- **Objective:** Choose the second stage of the cascade and keep its data split identical to E01.
- **Decision:** Second stage = a second CIFAR ResNet-18 trained with seed 43; escalated predictions average both models' softmax probabilities. Alternatives considered: a smaller first-stage model, or a larger second-stage model. New `data.split_seed: 42` separates the validation split from the training seed.
- **Results:** None.
- **Observations:** With the old code, seed 43 would have changed the split, so calibration images of one model could have been training images of the other.
- **Problems:** The two members share an architecture, so the gain from escalation may be small.
- **Next steps:** Train `E03-baseline-resnet18-seed43` on Colab.

### E02-temperature-scaling-resnet18-seed42: Temperature scaling of the E01 model

- **Date:** 2026-12-23
- **Experiment ID:** E02-temperature-scaling-resnet18-seed42
- **Objective:** Fit one temperature T for the E01 model on the calibration split.
- **Configuration:** `experiments/uncertainty/fit_temperature.py`, git commit `5c01345`, seed 42. L-BFGS on log(T), start T=1, max_iter=100, float64; objective: mean negative log-likelihood. Checkpoint epoch 90, SHA-256 `0e066ef673b2eeeee05dcaf556bf6442fe8636da6912a6d29174a9b60dd4e738`.
- **Dataset and model:** CIFAR-100 calibration split, 5000 images (`422688e1127aead3`); E01 ResNet-18. Test set not used.
- **Environment:** Tesla T4, PyTorch 2.14.1+cu130, Python 3.13.18.
- **Results:** T = 1.1455. Calibration split: NLL 0.9609 -> 0.9458; mean MSP 81.42% -> 77.75%; accuracy 75.58%. Files: `MyDrive/visiontrust/results/E02_temperature_resnet18_seed42/`.
- **Observations:** The model was mildly overconfident on average. These are fitting-split diagnostics, not evaluation results. Before fitting, the loaded checkpoint reproduced E01 validation accuracy (3780/5000).
- **Problems:** None during the run.
- **Next steps:** Implement and test ECE, Brier score, AUROC and risk-coverage metrics.

### E01-baseline-resnet18-seed42: First full CIFAR-100 baseline training

- **Date:** 2026-12-23
- **Experiment ID:** E01-baseline-resnet18-seed42
- **Objective:** Train the baseline CIFAR-100 ResNet-18 to establish a reference model for subsequent calibration and uncertainty-based cascade experiments.
- **Configuration:** `configs/default.yaml`; 100 epochs, batch size 128, SGD (lr 0.1, momentum 0.9, weight decay 5e-4), cosine scheduler, seed 42, deterministic enabled. Git commit `6e0d8b6`. No training overrides.
- **Dataset and model:** CIFAR-100 (train 40k / validation 5k, fingerprint `54dfa5a1851a7a2a` / calibration 5k, fingerprint `422688e1127aead3` / official test 10k). ResNet-18 with CIFAR stem, trained from scratch, 11,220,132 parameters.
- **Environment:** Google Colab, NVIDIA Tesla T4, PyTorch 2.14.1+cu130, Python 3.13.18.
- **Results:** 100 epochs completed. Best validation accuracy **75.60% at epoch 90**. Best checkpoint: `checkpoints/best.pt`; final checkpoint: `checkpoints/last.pt`. Both approximately 85.71 MB. Metrics: `metrics.csv`. Run directory: `MyDrive/visiontrust/results/baseline_cifar100_resnet18_seed42/`.
- **Observations:** Training accuracy reached 99.97% at epoch 90 while validation accuracy was 75.60%, indicating a substantial train-validation generalisation gap. At epoch 100, training accuracy was 99.97% and validation accuracy was 75.46%. The calibration and test loaders were held out from training. Checkpoint metadata confirms best epoch 90, best validation accuracy 0.756, and seed 42.
- **Problems:** Google Drive was unmounted during a later verification attempt; remounting restored access. No training failure or data-split mismatch was observed.
- **Next steps:** Preserve this checkpoint. Inspect the calibration and evaluation implementation before proceeding with temperature scaling, confidence calibration, and gate-threshold selection. Do not use the official test set for calibration or threshold tuning.


### NOTE-003: Methodology decision: separate calibration split (Option D)

- **Date:** 2026-12-13
- **Experiment ID:** NOTE-003
- **Objective:** Give every data split exactly one purpose, so that temperature scaling and gate thresholds are not fitted on the data used for checkpoint selection.
- **Timing:** decided **before any full training run and before any training results were observed**. The only runs so far are CPU smoke tests (synthetic data, and 2–5 real batches), which are not results.
- **Decision:** methodology §4.2 option D. The 50,000 CIFAR-100 training images are split into:
  - **train 40,000** (fingerprint `78ce313d80205269`): gradient-based training
  - **validation 5,000** (`54dfa5a1851a7a2a`, **unchanged** indices from NOTE-002): best-checkpoint selection
  - **calibration 5,000** (`422688e1127aead3`): temperature scaling and gate-threshold selection

  The official test set (10,000) is for final reporting only.
- **Configuration:** `configs/default.yaml` gains `data.calibration_size: 5000` and `data.calibration_seed: 2026` (fixed constant, independent of `experiment.seed`). Calibration indices are drawn from the 45,000-image pool left after the unchanged validation split. No model or training hyperparameter was changed.
- **Dataset and model:** CIFAR-100; ResNet-18 (CIFAR stem), from scratch, unchanged.
- **Results:** None.
- **Observations:** 313 instead of 352 batches per epoch (batch 128). Unit tests verify sizes, disjointness, full coverage, determinism, the unchanged validation indices, both fingerprints, and that the training script never iterates the calibration or test loaders.
- **Problems:** The validation split is still seeded by `experiment.seed`, so future multi-seed runs would get different splits unless the split seed is separated first (methodology §4.2, open point). Earlier smoke-test run folders cannot be resumed (their configs lack the new keys); they are kept, not deleted.
- **Next steps:** Commit and push; first full training run on Colab (`E01-baseline-resnet18-seed42`), checking both fingerprints in the log.

### NOTE-002: Scope decisions and baseline pipeline ready

- **Date:** 2026-12-13
- **Experiment ID:** NOTE-002
- **Objective:** Record the confirmed research scope and the state of the implementation before the first full training run.
- **Configuration:** `configs/default.yaml`: 100 epochs, batch 128, SGD (lr 0.1, momentum 0.9, weight decay 5e-4), cosine schedule, seed 42, deterministic on.
- **Dataset and model:** CIFAR-100 (45k train / 5k val, split fingerprint `54dfa5a1851a7a2a`; 10k test for reporting only); CIFAR-100-C for corruption evaluation (not downloaded yet). ResNet-18 with CIFAR stem (3×3 conv, stride 1, no max-pool), from scratch, 11,220,132 parameters.
- **Environment:** Windows 11 laptop, CPU only: Python 3.12.10, torch 2.15.0+cpu, torchvision 0.29.2+cpu.
- **Results:** No experiments run. CIFAR-100 downloaded via torchvision from the official source and verified (md5 `eb9058c3a382ffc7106e4002c42a8d85`). 51 unit tests pass; CPU smoke tests (synthetic data, and 5 real batches) are not results.
- **Observations:** Scope confirmed: replication-and-extension study of uncertainty-based cascades (single-threshold vs. window-based gating, accept / escalate / abstain) under corruption shift. Methodology v0.2, experiment plan and research questions v0.2 updated.
- **Problems:** The work being replicated is not yet identified; the second-stage model is not decided; "escalation aim" is not defined; the validation set may be reused for checkpoint selection, temperature scaling and thresholds (methodology §4.1–4.2, decision pending).
- **Next steps:** Decide methodology §4.2 before the full run; commit and push; first full training run on Colab (`E01-baseline-resnet18-seed42`).

### NOTE-001: Project initialisation

- **Date:** 2026-12-02
- **Experiment ID:** NOTE-001
- **Objective:** Set up the repository structure and research documentation.
- **Configuration:** N/A
- **Dataset and model:** N/A
- **Results:** No experiments run.
- **Observations:** Created the folder structure, README, research templates, provisional config, `pyproject.toml` and `tests/`. Project root is the existing Git repository folder.
- **Problems:** Environment not verified yet. Project folder is inside OneDrive, which may cause trouble with large datasets and virtual environments.
- **Next steps:** Verify Python and GPU; decide whether to move the project out of OneDrive; start the literature review.
