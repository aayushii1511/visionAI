# Methodology (Preliminary)

> **Status:** Draft v0.1. Items marked **[PROVISIONAL]** are not decided yet and may change after the literature review and baseline experiments. Record every change in the revision history at the bottom.

---

## 1. Dataset Selection

| Dataset | Role | Status |
|---------|------|--------|
| CIFAR-10 | Primary training and clean evaluation | **[PROVISIONAL]**: likely primary |
| CIFAR-10-C | Corruption / distribution-shift evaluation (test-only) | **[PROVISIONAL]** |
| CIFAR-100 | Harder task (100 classes) to check whether findings generalise | **[PROVISIONAL]**: optional, after CIFAR-10 works |
| CIFAR-100-C | Corrupted counterpart of CIFAR-100 | **[PROVISIONAL]**: only if CIFAR-100 is used |

**Rationale:** CIFAR images are small (32×32), so experiments fit a student GPU budget, and CIFAR-10-C provides a standard, reproducible set of corruptions.

**Important:** CIFAR-10-C is used **only for evaluation**. Models never train on corrupted images, because the point is to test behaviour under *unseen* shift.

## 2. Model Selection

| Model | Role | Notes |
|-------|------|-------|
| ResNet-18 | "Larger" reference model | **[PROVISIONAL]**: the CIFAR-adapted version (3×3 first conv, no initial max-pool) vs. the torchvision ImageNet version is not decided yet |
| MobileNetV3 (Small/Large) | Lightweight model | **[PROVISIONAL]**: which variant(s) is undecided |
| Others | Only if justified by the literature review | **[PROVISIONAL]** |

**Training from scratch vs. pretrained weights: [PROVISIONAL].** ImageNet-pretrained weights would change calibration behaviour and complicate comparisons. Whichever is chosen must be the same for all models.

## 3. Training and Validation Strategy

- **Data split:** CIFAR-10 has only train (50k) and test (10k) sets. A **validation set** (e.g. 5k images, **[PROVISIONAL]**) will be held out from the training set, with a fixed seed.
  - Validation is used for: model selection / early stopping (if used) and **fitting temperature scaling**.
  - The **test set is used only for final reporting.** Never tune anything on it.
- **Augmentation [PROVISIONAL]:** standard CIFAR augmentation (random crop with padding, horizontal flip). No corruption-style augmentation, because that would leak information about the test-time shift.
- **Optimiser and schedule [PROVISIONAL]:** SGD with momentum, cosine learning-rate schedule (see `configs/default.yaml`). To be confirmed by baseline runs.
- **Same training recipe for every model** where feasible, so that differences come from the architecture and method, not from tuning effort.

## 4. Corruption Evaluation

- Evaluate on every corruption type in CIFAR-10-C at severities 1–5.
- Report results **per corruption type, per severity**, and averaged over each severity level.
- Clean test results are reported alongside as "severity 0".

## 5. Uncertainty Estimation

Methods will be added **one at a time**, and each will be checked before the next is added.

| Method | Uncertainty score | Notes |
|--------|-------------------|-------|
| MSP | 1 − max softmax probability | Baseline, no extra cost |
| Temperature Scaling | MSP after scaling the logits by learned *T* | *T* fitted on clean validation data only |
| MC Dropout | **[PROVISIONAL]** score: e.g. predictive entropy over *K* passes | Standard ResNet-18 has **no dropout**, so dropout must be added (location and rate to be decided), which changes the model. Number of passes *K* to be decided. |
| Deep Ensembles | **[PROVISIONAL]** score: e.g. entropy of the averaged prediction | Ensemble size *M* to be decided (limited by compute) |

**Fairness note:** A model with dropout added for MC Dropout is a *different model* from the baseline. Its single-pass accuracy should be reported as well, so architecture changes are not mixed up with method effects.

## 6. Calibration Evaluation

- **Expected Calibration Error (ECE):** equal-width confidence bins (number of bins **[PROVISIONAL]**, e.g. 15). Because ECE depends on the binning, the bin count must be reported and kept fixed.
- **Brier Score:** a proper scoring rule, so no binning is needed.
- **Reliability diagrams** for visual inspection.
- **[PROVISIONAL]:** consider extra or alternative calibration metrics, depending on the literature review.

## 7. Error Detection

Framed as a binary task: *can the uncertainty score separate correct predictions from incorrect ones?*

- **AUROC:** positive class = *incorrect* prediction, score = uncertainty. 0.5 = no better than chance.
- **Risk–Coverage curve:** sort predictions from most to least confident, then plot the error rate (risk) against the fraction kept (coverage). **[PROVISIONAL]:** also report the area under it (AURC).
- **Caveat:** error-detection AUROC depends on the model's accuracy, because it changes how many positives there are. Comparisons across models must keep this in mind.

**Precision / Recall / F1** are reported for *classification* quality (macro-averaged across classes, **[PROVISIONAL]**), not as error-detection metrics.

## 8. Computational Efficiency Measurements

| Quantity | How (planned) |
|----------|---------------|
| Parameter count | Sum of model parameter sizes |
| Inference latency | Wall-clock time per batch / per image, after warm-up iterations, with GPU synchronisation before reading the timer |
| Throughput | Images per second |
| Peak GPU memory | PyTorch's CUDA memory statistics |
| Forward passes per prediction | 1 (MSP/TS), *K* (MC Dropout), *M* (ensemble) |

**[PROVISIONAL]:** batch size(s) used for timing; whether to also measure CPU-only inference (relevant for lightweight deployment).

All hardware and software versions (GPU, driver, CUDA, PyTorch) must be recorded next to timing results, because timings are not comparable across machines.

## 9. Reproducibility and Statistical Considerations

- **Seeds:** fixed and logged for every run (Python, NumPy, PyTorch).
- **Determinism:** turn on deterministic PyTorch options where practical. Note that some GPU operations stay non-deterministic.
- **Configs:** every run is driven by a YAML config, which is saved alongside its results.
- **Multiple runs [PROVISIONAL]:** train each configuration with several seeds (e.g. 3, depending on compute) and report mean ± standard deviation. A single run cannot show whether a difference is real.
- **Statistical comparison [PROVISIONAL]:** decide after the literature review whether to use confidence intervals (e.g. bootstrap over test samples) or significance tests.
- **Environment:** pin package versions once the environment is verified, and record the hardware.
- **Logging:** every run gets an ID and an entry in `research/research_log.md`.

## 10. Threats to Validity (to expand)

- Results on 32×32 CIFAR images may not carry over to high-resolution real-world images.
- CIFAR-10-C corruptions are synthetic and may not represent natural distribution shift.
- Limited compute restricts ensemble size, the number of seeds and hyperparameter tuning.
- Timing results depend on the hardware and software stack.

## Revision History

| Date | Version | Change |
|------|---------|--------|
| 2026-12-02 | 0.1 | Initial draft |
