# Methodology

> **Status:** v0.6 (2026-12-23). The scope decisions recorded on 2026-12-13 are marked **✅ Confirmed**. Items still open are marked **[PROVISIONAL]** (a working choice that may change) or **[TO DECIDE]** (no choice made yet). Record every change in the revision history at the bottom.

**Project:** *Evaluating Uncertainty-Based Cascaded Image Classification Under Corruption Shift.*

---

## 0. Type of Study

This is a **replication-and-extension empirical study**. It does **not** claim that window-based cascades, single-threshold gating or abstention are new algorithms. The contribution is a careful, reproducible evaluation of how these decision rules behave under corruption shift.

- **Work being replicated:** **[TO DECIDE]**. The paper(s) that define the window-based gating and abstention rules must be identified, read and cited in `literature_review.md` before the gating rules in §6 are finalised. No citation is given here until then.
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

**Second-stage (escalation) model: [TO DECIDE].** A cascade needs at least two models of different cost. ResNet-18 is the *initial* architecture. Which model is the cheaper first stage and which is the stronger second stage is still to be decided. Options include a lighter model (e.g. MobileNetV3) in front of ResNet-18, or ResNet-18 in front of a larger model. Every model in the cascade uses the training recipe in §3 where feasible.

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
| Calibration | 5,000 | Official training set | Temperature scaling and gate-threshold selection | `422688e1127aead3` | ✅ Split implemented; its uses are planned |
| Clean test | 10,000 | Official test set | **Final reporting only** | — | ✅ Never used in training |
| CIFAR-100-C | 10,000 per corruption × severity | Corrupted official test set | **Final reporting only** | — | ⏳ Not implemented |

**How the split is made (two seeded steps, `src/visiontrust/data/cifar.py`):**
1. **Validation:** the 50,000 training indices are permuted with a dedicated generator seeded with `experiment.seed` (42). The first 5,000 become validation, and the other 45,000 form the training pool. This is exactly the original split, so the validation indices and their fingerprint are unchanged.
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

**Open point [TO DECIDE] for multi-seed runs:** the validation split is seeded with `experiment.seed`. A future run with another seed (e.g. 0) would therefore get a different validation split, and so a different train/calibration pool. If multi-seed runs should share one fixed split, the split seed has to be separated from the training seed first. That separation must keep seed 42 for the existing split.

## 5. Confidence and Uncertainty Scores

These scores are the gating signal of the first-stage model.

| Score | Definition | Status |
|-------|------------|--------|
| MSP | Maximum softmax probability (higher = more confident) | Planned (primary) |
| Temperature-scaled MSP | MSP after dividing the logits by a temperature *T* fitted on the **calibration split** (see §4) | Planned |
| Others (e.g. predictive entropy, margin) | **[PROVISIONAL]** | Only if justified by the literature review |
| MC Dropout, Deep Ensembles | **[PROVISIONAL]** optional extensions | Standard ResNet-18 has **no dropout**, so MC Dropout would change the model, and that would have to be reported. Ensembles multiply the training cost. |

## 6. Cascade Gating

Every test image first goes through the first-stage model, which produces a prediction and a confidence score *s*. A **gate** then decides what happens next:

- **Accept:** keep the first-stage prediction.
- **Escalate:** send the image to the second-stage model and use its prediction.
- **Abstain:** give no prediction (the image is "rejected", e.g. sent to a human).

| Rule | Thresholds | Decisions |
|------|-----------|-----------|
| **Single-threshold gating** | one threshold τ | *s* ≥ τ → accept; *s* < τ → escalate |
| **Window-based gating** | two thresholds τ_low < τ_high | *s* ≥ τ_high → accept; τ_low ≤ *s* < τ_high → escalate; *s* < τ_low → abstain |

**[PROVISIONAL]:** these rules are the working definitions. They must be matched to the exact rules of the replicated work (§0). These details are also **[TO DECIDE]**:
- whether the second stage may abstain as well;
- whether single-threshold gating gets an abstain variant (accept/abstain only, i.e. plain selective classification) as an extra reference;
- the criterion for choosing thresholds, e.g. a target coverage, a target escalation budget or a target selective risk.

**Protocol rules:**
1. Thresholds are chosen on the **clean calibration split only**, by a criterion fixed in advance.
2. They are then **frozen** and applied unchanged to the clean test set and to every CIFAR-100-C corruption and severity. Re-tuning thresholds on shifted data is not allowed; the point is to see how fixed gates behave under unseen shift.
3. Gating is evaluated **offline from saved logits** of both stages (see `docs/architecture.md`). Cost is computed from measured per-model costs and the observed decision rates.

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

## 10. Threats to Validity (to expand)

- **Image resolution:** results on 32×32 CIFAR images may not carry over to high-resolution images.
- **Synthetic corruptions:** CIFAR-100-C corruptions are synthetic and may not represent natural distribution shift.
- **Smaller training set:** training uses 40,000 images, because 5,000 are held out for calibration (§4.1). Keep this in mind when comparing accuracy with published numbers.
- **Single seed:** the initial run uses one seed (42), so conclusions about small differences are not possible until more seeds are run.
- **Unverified gating definitions:** the gating rules (§6) are working definitions until checked against the replicated work.
- **Limited compute:** the student budget limits the number of seeds, second-stage models and any tuning.
- **Hardware-dependent timing:** timing results depend on the hardware and software stack.

## Revision History

| Date | Version | Change |
|------|---------|--------|
| 2026-12-02 | 0.1 | Initial draft (CIFAR-10 primary, scope provisional) |
| 2026-12-13 | 0.2 | Confirmed scope: cascaded classification under corruption shift; CIFAR-100 / CIFAR-100-C; ResNet-18 CIFAR stem from scratch; baseline recipe. Added cascade gating (§6), selective-prediction/cascade metrics (§7), data-split usage and the validation-reuse limitation (§4). |
| 2026-12-13 | 0.3 | Option D adopted before any training results: 40k train / 5k validation (unchanged indices) / 5k calibration (seed 2026). Temperature and gate thresholds are now fitted on the calibration split (§4, §5, §6). |
| 2026-12-23 | 0.4 | ECE binning convention fixed (§7). |
| 2026-12-23 | 0.5 | Brier score convention fixed (§7). |
| 2026-12-23 | 0.6 | AUROC and AURC conventions fixed (§7). |
