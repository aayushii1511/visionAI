# Methodology

> **Status:** v1.0 (2026-12-28). The scope decisions recorded on 2026-12-13 are marked **✅ Confirmed**. Items still open are marked **[PROVISIONAL]** (a working choice that may change) or **[TO DECIDE]** (no choice made yet). Record every change in the revision history at the bottom.

**Project:** *Evaluating Uncertainty-Based Cascaded Image Classification Under Corruption Shift.*

---

## 0. Type of Study

This is a **replication-and-extension empirical study**. It does **not** claim that window-based cascades, single-threshold gating or abstention are new algorithms. The contribution is a careful, reproducible evaluation of how these decision rules behave under corruption shift.

- **Work being replicated:** Xia & Bouganis, *Window-Based Early-Exit Cascades for Uncertainty Estimation* (ICCV 2023): window-based gating in a cascade of ensemble members (§6). See `literature_review.md` §2.
- **Framework:** PyTorch / torchvision ✅ Confirmed.

## 1. Datasets ✅ Confirmed

| Dataset | Role | Notes |
|---------|------|-------|
| **CIFAR-100** | Training, validation and clean test evaluation | 100 classes, 32×32 colour images, 50,000 official training and 10,000 official test images. Downloaded automatically by torchvision. |
| **CIFAR-100-C** | Corruption-shift evaluation **only** | Corrupted versions of the CIFAR-100 **test** images at severities 1–5 (Hendrycks & Dietterich, ICLR 2019). Manual download; see `datasets/README.md`. Loader **not implemented yet**. |

**Rules:**
- No model is ever trained, tuned or given thresholds on corrupted images. The point is to test behaviour under **unseen** shift.
- All corruption types shipped in the CIFAR-100-C release are evaluated. The exact list is recorded from the downloaded files, not from memory.

## 2. Model ✅ Confirmed (first stage)

**ResNet-18 with a CIFAR stem**, trained **from scratch** (no pretrained weights). It is implemented in `src/visiontrust/models/resnet.py`.

| Layer | ImageNet ResNet-18 | Our CIFAR ResNet-18 |
|-------|--------------------|---------------------|
| First conv | 7×7, stride 2 | **3×3, stride 1**, padding 1 |
| Initial max-pool | 3×3, stride 2 | **removed** |
| Classifier | 512 → 1000 | 512 → **100** |

- **Why change the stem:** the ImageNet stem shrinks the input 4× before the first residual block. On 32×32 images that discards most spatial detail. All residual blocks are unchanged.
- **Size:** 11,220,132 parameters.
- **Output:** the model returns raw **logits**. Softmax, temperature scaling and gating are applied outside the model, so every method works on the same saved logits.
- **Why from scratch:** ImageNet weights would not fit the modified stem and would change calibration behaviour. The code rejects `pretrained: true`.

**Second-stage (escalation) model: ✅ Decided 2026-12-23.** A second CIFAR ResNet-18 with the same recipe and data split, trained with seed 43. The escalated prediction is the average of the two models' softmax probabilities (a 2-member ensemble, following Xia & Bouganis, ICCV 2023). Both stages have the same compute cost.

## 3. Baseline Training Recipe ✅ Confirmed

These are the values in `configs/default.yaml`, and the values the code uses:

| Setting | Value |
|---------|-------|
| Epochs | 100 |
| Batch size | 128 |
| Loss | Cross-entropy |
| Optimizer | SGD, learning rate 0.1, momentum 0.9 (no Nesterov), weight decay 5×10⁻⁴ (applied to all parameters) |
| LR schedule | Cosine annealing over 100 epochs, stepped once per epoch, no warm-up |
| Augmentation (training only) | Random crop 32×32 after 4-pixel zero padding, random horizontal flip |
| Preprocessing (all splits) | Per-channel normalisation with CIFAR-100 mean (0.5071, 0.4865, 0.4409) and std (0.2673, 0.2564, 0.2762) |
| Seed | 42 for the initial run |
| Deterministic mode | On (`torch.use_deterministic_algorithms(True, warn_only=True)`, cuDNN deterministic). A few CUDA operations have no deterministic version, so GPU runs may still differ very slightly. |
| Checkpoints | `last.pt` after every epoch; `best.pt` = epoch with the highest **validation** accuracy |

The augmentation and normalisation rows were not part of the explicit scope decision of 2026-12-13. They are the standard CIFAR choices implemented in the code, and they are what the baseline run will use.

**No corruption-style augmentation** is used, because it would leak information about the test-time shift.

## 4. Data Splits and How Each Is Used

✅ **Confirmed 2026-12-13 (before any training results existed): one split, one job.**

| Split | Size | Source | Single purpose | Fingerprint | Status |
|-------|------|--------|----------------|-------------|--------|
| Train | 40,000 | Official training set | Gradient-based training | `78ce313d80205269` | ✅ Implemented |
| Validation | 5,000 | Official training set | Best-checkpoint selection (`best.pt`) | `54dfa5a1851a7a2a` | ✅ Implemented |
| Calibration | 5,000 | Official training set | Temperature scaling and gate-threshold selection | `422688e1127aead3` | ✅ Implemented and used |
| Clean test | 10,000 | Official test set | **Final reporting only** | — | ✅ Never used in training |
| CIFAR-100-C | 10,000 per corruption × severity | Corrupted official test set | **Final reporting only** | — | ✅ Evaluated |

**How the split is made (two seeded steps, `src/visiontrust/data/cifar.py`):**
1. **Validation:** the 50,000 training indices are permuted with a dedicated generator seeded with `data.split_seed` (42). The first 5,000 become validation, and the other 45,000 form the training pool. This is exactly the original split, so the validation indices and their fingerprint are unchanged.
2. **Calibration:** the 45,000 pool indices (in ascending order) are permuted with a second dedicated generator seeded with `data.calibration_seed` (**2026**, a fixed constant chosen on 2026-12-13). The first 5,000 become calibration, and the other 40,000 are training.

**Guarantees, checked by unit tests:**
- The three subsets are disjoint and together cover all 50,000 indices exactly once.
- Validation is identical to the original split.
- Both fingerprints match the recorded values.
- The training code receives only the train and validation loaders. A test runs the real training script with calibration and test loaders that fail if they are ever iterated.

**Fingerprints:** a fingerprint is the first 16 hex characters of the SHA-256 of the comma-joined sorted indices. The validation and calibration fingerprints are logged and saved in each run's `config.yaml`, and `--resume` refuses a run whose split differs. Later scripts (temperature scaling, gating) must check them before using the splits.

### 4.1 Why a separate calibration split

Without it, the same 5,000 validation images would have chosen the checkpoint, fitted the temperature *and* chosen the gating thresholds. Numbers measured there would be optimistic, and the temperature and thresholds would be fitted on data the checkpoint was already selected on. With the calibration split, each decision is made on its own data, and calibration and gating quality are still reported only on the test set and CIFAR-100-C.

Two limitations remain:
- **Calibration-split numbers are not independent estimates.** Metrics measured on the calibration split after fitting *T* or thresholds there are optimistic, and are not reported as results.
- **Fewer training images.** Training uses 40,000 instead of 45,000 images: 313 instead of 352 batches per epoch at batch size 128. No hyperparameter was changed; the cosine schedule is per-epoch and unaffected. Accuracy may differ slightly from setups that train on 45,000 or 50,000 images, which matters when comparing with literature values.

### 4.2 Options that were considered (decision record)

| Option | Decision |
|--------|----------|
| A. Keep the 45k/5k split and reuse validation for everything | Rejected: validation reuse (§4.1) |
| B. Pre-register the final-epoch checkpoint and use validation for calibration | Rejected in favour of D |
| C. Split the 5,000 validation images in half | Rejected: 2,500 images (25 per class) is too few for threshold tuning |
| **D. Separate 5,000-image calibration split from the training pool (40k / 5k / 5k)** | ✅ **Chosen** 2026-12-13, before the first full training run. The validation indices were kept unchanged. |

**Split seed (✅ fixed 2026-12-23):** the validation split uses `data.split_seed` (42), independent of the training seed (`experiment.seed`). All models therefore share the same train, validation and calibration images, and the E01 split is unchanged.

## 5. Confidence and Uncertainty Scores

These scores are the gating signal of the first-stage model.

| Score | Definition | Status |
|-------|------------|--------|
| MSP | Maximum softmax probability (higher = more confident) | Planned (primary) |
| Temperature-scaled MSP | MSP after dividing the logits by a temperature *T* fitted on the **calibration split** (see §4) | Planned |
| Others (e.g. predictive entropy, margin) | **[PROVISIONAL]** | Only if justified by the literature review |
| MC Dropout, Deep Ensembles | **[PROVISIONAL]** optional extensions | Standard ResNet-18 has **no dropout**, so MC Dropout would change the model, and that would have to be reported. Ensembles multiply the training cost. |

## 6. Cascade Gating

✅ **Fixed 2026-12-23**, before any test-set or corruption results. Implemented in `src/visiontrust/cascade/gating.py`.

**Stages.** Stage 1 is the seed-42 ResNet-18. Stage 2 adds the seed-43 ResNet-18 and averages the two softmax outputs. The score *s* at either stage is the maximum probability (MSP, no temperature scaling in the primary analysis, as in Xia & Bouganis). Temperature-scaled MSP is a secondary analysis.

**Decision, identical for both gates:**
1. Escalate if the stage-1 score satisfies low ≤ *s* < high.
2. Accept if the final score (stage 2 if escalated, else stage 1) is ≥ τ; otherwise **abstain**.

| Gate | low, high |
|------|-----------|
| Single-threshold | low = 0; high = score below which 20% of calibration images fall |
| Window-based | scores at the 10th and 30th percentiles, i.e. ±10% of images around the stage-1 boundary for 80% coverage |

**Protocol:**
- All thresholds are chosen on the **calibration split** for **80% coverage** and **20% escalation**, then frozen for the clean test set and every CIFAR-100-C condition.
- References: stage 1 alone (0% escalation) and the full two-model ensemble (100% escalation).
- Cost is the number of models run per image: 1 + escalation rate (equal-cost stages). This is theoretical compute, not measured latency.
- Gates are evaluated offline from saved logits.
- **[TO DECIDE]:** also report the reverse model order (seed 43 first) and average the two, as the paper does; other coverage and escalation levels as a sensitivity check.

**Change from v0.1–0.3:** single-threshold gating can now abstain too, so the two gates can be compared at matched coverage.

## 7. Evaluation Metrics

All metrics are reported for the clean test set ("severity 0") and for each CIFAR-100-C corruption type × severity, plus the average over corruptions at each severity.

| Group | Metric | Definition |
|-------|--------|------------|
| Classification | Accuracy | Fraction correct (per model, and for the full cascade) |
| | Macro precision / recall / F1 | **[PROVISIONAL]** supporting metrics |
| Confidence | Mean confidence | Average MSP |
| Calibration | ECE | Top-label confidence (MSP), 15 equal-width bins (`evaluation.ece_num_bins`), each bin (lower, upper], empty bins skipped, bins weighted by their share of images. ✅ Fixed 2026-12-23, before any test-set results. Other bin counts may be reported as a sensitivity check only. |
| | Brier score | Proper scoring rule, no binning. Per image, squared error summed over all 100 classes, then averaged over images (range 0 to 2). ✅ Fixed 2026-12-23. |
| | Reliability diagrams | Visual check |
| Selective prediction | Coverage | Fraction of images that receive a prediction (not abstained) |
| | Selective risk | Error rate among the images that receive a prediction |
| | Risk–coverage curve, AURC | Images answered in order of decreasing confidence; risk = error rate among those answered. AURC = mean risk over coverages 1/N … 1 (lower is better). Tied confidences share their errors evenly. ✅ Fixed 2026-12-23. |
| Cascade | Escalation rate | Fraction of images sent to the second stage |
| | Abstention rate | Fraction of images with no prediction (= 1 − coverage) |
| | **Escalation aim** | **[DEFINITION NEEDED]** This term comes from the scope decisions, but its exact definition has not been written down yet. Candidates: (a) accuracy gain on escalated images (second stage correct minus first stage correct); (b) fraction of escalated images the first stage would have got wrong. Define it before implementing. |
| Error detection | AUROC (correct vs. incorrect) | Positive class = incorrect prediction; score = uncertainty (negative confidence); ties count half. Depends on accuracy, so compare across models with care. ✅ Fixed 2026-12-23. |
| Cost | Expected cost per image | cost(stage 1) + escalation rate × cost(stage 2), using measured latency and/or FLOPs |
| | Parameter count, latency, throughput, peak memory | See §8 |

## 8. Computational Cost Measurements

| Quantity | How (planned) |
|----------|---------------|
| Parameter count | Sum of model parameter sizes (ResNet-18 CIFAR: 11,220,132) |
| Inference latency | Wall-clock time per batch / per image, after warm-up, with GPU synchronisation before reading the timer |
| Throughput | Images per second |
| Peak GPU memory | PyTorch CUDA memory statistics |
| FLOPs | **[PROVISIONAL]**, only if a reliable counter is used and documented |

**[PROVISIONAL]:** the batch size used for timing. All hardware and software versions (GPU, driver, CUDA, PyTorch) are recorded next to timing results, because timings cannot be compared across machines.

## 9. Reproducibility and Statistics

- **Seeds:** seed 42 for the initial run ✅. The seed is fixed and logged; Python, NumPy and PyTorch are all seeded.
- **Determinism:** deterministic mode on ✅ (see §3 for its limits on GPU).
- **Configs:** every run saves its YAML config (including command-line overrides and the validation fingerprint) in its run folder and inside every checkpoint.
- **Code version:** the training log records the git commit (marked `-dirty` if there are uncommitted changes). Full runs should be started from a clean, pushed commit.
- **Multiple seeds [PROVISIONAL]:** repeat key configurations with several seeds (e.g. 3, depending on compute) and report mean ± standard deviation. A single run cannot show whether a difference is real.
- **Statistical comparison [PROVISIONAL]:** bootstrap confidence intervals over test images, or significance tests, to be decided after the literature review.
- **Logging:** every run gets an ID and an entry in `research/research_log.md`.

### 9.1 Final evaluation plan

✅ **Fixed 2026-12-27, before any test-set or CIFAR-100-C results.**

- **Frozen:** the gates (§6) and the temperature come from the calibration split only.
- **Primary comparison:** selective risk at matched 80% coverage, window minus single threshold, stage order seed 42 then seed 43, on (a) the clean test set and (b) each severity, averaged over the 15 standard corruptions.
- **Secondary:** coverage, selective risk and escalation with the frozen thresholds; accuracy, ECE, Brier, error-detection AUROC and AURC; comparison with always running both models; reverse stage order; temperature-scaled MSP; the 4 extra corruptions, reported separately.
- **Uncertainty:** paired bootstrap over test images, using the same resampled images across corruptions.
- All results are reported, whatever they show.

### 9.2 Replication with a second model pair

✅ **Fixed 2026-12-28, before any test-set or CIFAR-100-C results of this pair.**

- **Pair B:** stage 1 = seed 44, stage 2 = seed 45. It shares no model with pair A (seeds 42, 43).
- **Procedure:** identical scripts and settings (`run_gating.py`, `run_test_evaluation.py`, `analyze_gating.py`), with separate output folders. The experiment IDs written inside the JSON files are those of pair A; the folder name identifies the pair.
- **Predictions, taken from the pair A results** (window minus single threshold, selective risk at 80% coverage):
  1. Equal model-2 use of 20%: negative at severities 0 to 5.
  2. Equal model-2 use of 30%: negative at severities 1 to 5; no prediction for clean images.
  3. Frozen thresholds: negative on clean images; positive at severities 1 to 5, with the window using model 2 less often.
- **Criterion:** a prediction is replicated if the difference has the predicted sign and its 95% interval excludes zero. All are reported.
- **Limit:** the test images are the same as for pair A, so this tests sensitivity to model training, not to new images.

## 10. Threats to Validity (to expand)

- **Image resolution:** results on 32×32 CIFAR images may not carry over to high-resolution images.
- **Synthetic corruptions:** CIFAR-100-C corruptions are synthetic and may not represent natural distribution shift.
- **Smaller training set:** training uses 40,000 images, because 5,000 are held out for calibration (§4.1). Keep this in mind when comparing accuracy with published numbers.
- **Few training runs:** two model pairs (seeds 42/43 and 44/45), evaluated on the same test images.
- **Adapted gating rules:** the rules in §6 are adapted from Xia & Bouganis (2023) to a setting where both gates may abstain, so this is not an exact replication.
- **Limited compute:** the student budget limits the number of seeds, second-stage models and any tuning.
- **Hardware-dependent timing:** timing results depend on the hardware and software stack.

**Status at the end of the experiments:** latency and FLOP measurements and "escalation aim" were not done. Temperature-scaled gating was run after the unscaled results. Reverse order was run; other coverage and escalation levels were explored only through the equal-use analysis (20% and 30%). The sections above are kept as planned.

## Revision History

| Date | Version | Change |
|------|---------|--------|
| 2026-12-02 | 0.1 | Initial draft (CIFAR-10 primary, scope provisional) |
| 2026-12-13 | 0.2 | Confirmed scope: cascaded classification under corruption shift; CIFAR-100 / CIFAR-100-C; ResNet-18 CIFAR stem from scratch; baseline recipe. Added cascade gating (§6), selective-prediction/cascade metrics (§7), data-split usage and the validation-reuse limitation (§4). |
| 2026-12-13 | 0.3 | Option D adopted before any training results: 40k train / 5k validation (unchanged indices) / 5k calibration (seed 2026). Temperature and gate thresholds are now fitted on the calibration split (§4, §5, §6). |
| 2026-12-23 | 0.4 | ECE binning convention fixed (§7). |
| 2026-12-23 | 0.5 | Brier score convention fixed (§7). |
| 2026-12-23 | 0.6 | AUROC and AURC conventions fixed (§7). |
| 2026-12-23 | 0.7 | Second stage decided (ResNet-18, seed 43); split seed separated from training seed. |
| 2026-12-23 | 0.8 | Gating rules fixed (§6): both gates may abstain; 80% coverage, 20% escalation. |
| 2026-12-27 | 0.9 | Final evaluation plan fixed (§9.1). |
| 2026-12-28 | 1.0 | Replication plan for a second model pair fixed (§9.2). |
