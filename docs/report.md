# Evaluating Uncertainty-Based Cascaded Image Classification Under Corruption Shift

## Abstract

A two-model cascade can save computation by calling the second model only for some images. We compare two rules for choosing those images, a **single confidence threshold** and a **window** around the accept/reject boundary (Xia & Bouganis, ICCV 2023), using CIFAR ResNet-18 models on CIFAR-100 and CIFAR-100-C. When both rules send the same share of images to the second model, the window rule made fewer errors among answered images under every corruption severity, in two independent model pairs. The gain was small (about 0.2 to 1.1 percentage points). When the thresholds were instead fixed on clean data, the window rule was better on clean images but worse under stronger corruption, where it also called the second model much less often. Neither rule kept the intended 80% coverage under corruption.

## 1. Question

When images are corrupted, how does window-based gating compare with single-threshold gating? This is a replication and extension at small scale, not a new method. Related work is in [literature_review.md](../research/literature_review.md).

## 2. Method

**Data.** CIFAR-100 split into 40,000 training, 5,000 validation (checkpoint choice), 5,000 calibration (temperature and thresholds) and 10,000 official test images. CIFAR-100-C supplies corrupted copies of the test images. Test data were never used for training or tuning.

**Models.** ResNet-18 with a CIFAR stem, trained from scratch for 100 epochs (SGD, learning rate 0.1, momentum 0.9, weight decay 5e-4, cosine schedule, batch 128, random crop and flip). Pair A uses training seeds 42 and 43; pair B uses seeds 44 and 45.

**Cascade.** Model 1 gives a confidence (its largest softmax probability). If the gate escalates the image, model 2 also runs and the two probability vectors are averaged. The image is answered if the final confidence reaches a threshold, otherwise the system abstains.

- *Single threshold:* escalate the least confident images.
- *Window:* escalate images whose confidence is near the accept/reject boundary.

Thresholds were set on the calibration split for 80% coverage and 20% escalation.

**Measures.**

- *Selective risk at 80% coverage:* error rate among the 80% most confident final answers **in that condition**. This puts methods on equal terms; it needs that condition's confidence scores but no labels.
- *Coverage and error with frozen thresholds:* what actually happens when the clean-data thresholds are applied unchanged.
- *Cost:* share of images sent to model 2. Latency and FLOPs were not measured.
- *Uncertainty:* 95% intervals from a paired bootstrap over test images (1,000 resamples).

Severity 0 is the clean test set. Severities 1 to 5 are averages over the 15 standard corruptions.

The evaluation plan was written before the test results ([methodology.md](../research/methodology.md) §9.1), and the predictions for pair B before pair B's test results (§9.2).

## 3. Results

### 3.1 Errors at 80% coverage (%), frozen escalation thresholds

Pair A

| Severity | Model 1 accuracy | Model 1 only | Single | Window | Both |
|---|---|---|---|---|---|
| 0 | 75.1 | 14.24 | 13.71 | 12.60 | 12.44 |
| 1 | 62.2 | 28.47 | 26.77 | 26.92 | 25.97 |
| 2 | 54.2 | 37.46 | 35.37 | 35.88 | 34.62 |
| 3 | 47.7 | 44.81 | 42.76 | 43.48 | 42.18 |
| 4 | 41.0 | 52.70 | 50.63 | 51.51 | 50.16 |
| 5 | 31.5 | 63.62 | 61.89 | 62.75 | 61.55 |

Pair B

| Severity | Model 1 accuracy | Model 1 only | Single | Window | Both |
|---|---|---|---|---|---|
| 0 | 74.7 | 14.58 | 14.08 | 13.18 | 12.69 |
| 1 | 62.0 | 28.62 | 26.88 | 26.93 | 25.86 |
| 2 | 54.0 | 37.69 | 35.41 | 35.96 | 34.54 |
| 3 | 47.7 | 44.86 | 42.68 | 43.43 | 42.03 |
| 4 | 41.1 | 52.61 | 50.45 | 51.28 | 49.90 |
| 5 | 31.4 | 63.72 | 61.51 | 62.58 | 61.07 |

![Errors at 80% coverage by severity](figures/risk_vs_severity.png)

### 3.2 Share of images sent to model 2 (%), frozen thresholds

| Severity | A: single | A: window | B: single | B: window |
|---|---|---|---|---|
| 0 | 19.9 | 19.7 | 19.6 | 20.5 |
| 1 | 31.5 | 26.1 | 31.0 | 26.1 |
| 2 | 37.9 | 29.1 | 36.8 | 28.7 |
| 3 | 42.2 | 31.1 | 40.4 | 30.2 |
| 4 | 45.9 | 32.7 | 44.1 | 31.8 |
| 5 | 50.9 | 34.7 | 49.0 | 33.5 |

![Model 2 use by severity](figures/model2_use.png)

### 3.3 Window minus single threshold

Percentage points with 95% intervals. **Negative means the window makes fewer errors.**

Pair A

| Severity | Frozen thresholds (planned) | Equal use 20% (exploratory) | Equal use 30% (exploratory) |
|---|---|---|---|
| 0 | -1.11 [-1.40, -0.71] | -1.09 [-1.39, -0.69] | -0.11 [-0.36, +0.08] |
| 1 | +0.15 [+0.02, +0.28] | -0.78 [-0.89, -0.67] | -0.29 [-0.36, -0.21] |
| 2 | +0.51 [+0.39, +0.64] | -0.75 [-0.87, -0.67] | -0.33 [-0.40, -0.24] |
| 3 | +0.72 [+0.58, +0.85] | -0.64 [-0.74, -0.54] | -0.27 [-0.34, -0.19] |
| 4 | +0.88 [+0.76, +1.02] | -0.59 [-0.68, -0.48] | -0.25 [-0.32, -0.16] |
| 5 | +0.86 [+0.74, +0.98] | -0.39 [-0.47, -0.30] | -0.19 [-0.26, -0.12] |

Pair B

| Severity | Frozen thresholds | Equal use 20% | Equal use 30% |
|---|---|---|---|
| 0 | -0.90 [-1.25, -0.55] | -0.86 [-1.19, -0.50] | -0.17 [-0.40, +0.03] |
| 1 | +0.05 [-0.08, +0.20] | -0.88 [-1.00, -0.76] | -0.33 [-0.40, -0.25] |
| 2 | +0.55 [+0.42, +0.70] | -0.80 [-0.90, -0.70] | -0.32 [-0.41, -0.26] |
| 3 | +0.76 [+0.62, +0.90] | -0.67 [-0.75, -0.56] | -0.29 [-0.38, -0.21] |
| 4 | +0.82 [+0.69, +0.96] | -0.54 [-0.63, -0.45] | -0.27 [-0.34, -0.19] |
| 5 | +1.07 [+0.95, +1.20] | -0.34 [-0.42, -0.26] | -0.21 [-0.29, -0.15] |

![Window minus single threshold](figures/window_minus_single.png)

"Equal use" resets the escalation thresholds in each condition, using confidence scores only, so both rules call model 2 equally often. For pair A this analysis was chosen **after** seeing the first results, so it is exploratory. For pair B it was predicted in advance.

**Replication:** 16 of 17 predictions held. The exception was frozen thresholds at severity 1, where the difference had the predicted sign but its interval included zero.

### 3.4 What happens to coverage

Share answered and error among the answered images (%), with all thresholds frozen.

| Severity | A: single answered / error | A: window answered / error | B: single answered / error | B: window answered / error |
|---|---|---|---|---|
| 0 | 80.6 / 13.9 | 80.1 / 12.6 | 80.8 / 14.4 | 79.8 / 13.0 |
| 1 | 69.1 / 23.0 | 67.8 / 21.3 | 69.5 / 23.4 | 67.6 / 21.2 |
| 2 | 62.6 / 29.2 | 60.9 / 27.2 | 63.6 / 29.8 | 61.1 / 27.3 |
| 3 | 58.2 / 35.7 | 56.2 / 33.5 | 60.0 / 36.1 | 57.1 / 33.5 |
| 4 | 54.2 / 43.0 | 51.9 / 40.9 | 56.1 / 43.5 | 52.9 / 40.8 |
| 5 | 49.2 / 53.6 | 46.4 / 51.4 | 51.0 / 53.7 | 47.2 / 50.9 |

### 3.5 Calibration and error detection

Each cell is ECE (%) / Brier score / AUROC for detecting errors / AURC. Lower is better except for AUROC.

Pair A

| Severity | Model 1 | Model 1, temperature scaled | Both models |
|---|---|---|---|
| 0 | 6.5 / 0.350 / 0.874 / 0.070 | 3.7 / 0.346 / 0.872 / 0.071 | 2.7 / 0.322 / 0.878 / 0.061 |
| 1 | 10.5 / 0.521 / 0.833 / 0.175 | 6.6 / 0.511 / 0.831 / 0.176 | 5.4 / 0.481 / 0.841 / 0.157 |
| 2 | 13.6 / 0.623 / 0.811 / 0.247 | 9.0 / 0.607 / 0.810 / 0.248 | 7.6 / 0.575 / 0.818 / 0.224 |
| 3 | 16.9 / 0.708 / 0.789 / 0.318 | 11.6 / 0.688 / 0.788 / 0.318 | 10.6 / 0.656 / 0.799 / 0.293 |
| 4 | 20.8 / 0.800 / 0.765 / 0.398 | 15.3 / 0.774 / 0.764 / 0.399 | 14.2 / 0.743 / 0.774 / 0.374 |
| 5 | 26.8 / 0.930 / 0.735 / 0.517 | 20.7 / 0.895 / 0.734 / 0.517 | 19.8 / 0.868 / 0.744 / 0.493 |

Pair B

| Severity | Model 1 | Model 1, temperature scaled | Both models |
|---|---|---|---|
| 0 | 6.5 / 0.354 / 0.875 / 0.072 | 3.9 / 0.350 / 0.873 / 0.073 | 2.6 / 0.323 / 0.873 / 0.063 |
| 1 | 10.3 / 0.521 / 0.835 / 0.175 | 6.6 / 0.511 / 0.833 / 0.176 | 5.4 / 0.479 / 0.841 / 0.156 |
| 2 | 13.8 / 0.627 / 0.809 / 0.251 | 9.4 / 0.612 / 0.808 / 0.252 | 8.1 / 0.576 / 0.820 / 0.224 |
| 3 | 17.5 / 0.718 / 0.784 / 0.323 | 12.5 / 0.698 / 0.783 / 0.324 | 11.3 / 0.662 / 0.797 / 0.294 |
| 4 | 21.3 / 0.809 / 0.757 / 0.403 | 16.0 / 0.784 / 0.756 / 0.404 | 14.9 / 0.750 / 0.770 / 0.374 |
| 5 | 27.3 / 0.940 / 0.727 / 0.521 | 21.4 / 0.906 / 0.727 / 0.521 | 20.4 / 0.873 / 0.742 / 0.489 |

![Reliability diagrams](figures/reliability.png)

Temperature scaling lowered calibration error at every severity but left AUROC almost unchanged. Calibration error still rose steeply with severity.

### 3.6 Reverse model order and extra corruptions

Window minus single threshold (points), frozen thresholds. These have **no intervals**.

| Severity | A: reverse order | B: reverse order | A: extra corruptions | B: extra corruptions |
|---|---|---|---|---|
| 0 | -1.08 | -0.74 | – | – |
| 1 | +0.01 | -0.02 | -0.14 | -0.26 |
| 2 | +0.28 | +0.44 | +0.70 | +0.83 |
| 3 | +0.43 | +0.47 | +0.72 | +0.77 |
| 4 | +0.64 | +0.68 | +0.50 | +0.69 |
| 5 | +0.66 | +0.67 | +0.96 | +1.20 |

With the model order reversed the pattern was the same: window ahead on clean images, about level at severity 1, behind from severity 2. On the 4 extra corruptions the window was ahead at severity 1 and behind from severity 2.

### 3.7 Gating with temperature-scaled confidence

Each model was given its own temperature, fitted on the calibration split (pair A: 1.1455 and 1.1371; pair B: 1.1406 and 1.1753), and the thresholds were fitted again. This was planned before the test results but run after the unscaled results were seen.

Window minus single threshold (points) with temperature scaling, with 95% intervals:

| Severity | A: frozen thresholds | B: frozen thresholds | A: equal use 20% | B: equal use 20% |
|---|---|---|---|---|
| 0 | -1.01 [-1.34, -0.62] | -0.80 [-1.21, -0.46] | -1.00 [-1.34, -0.61] | -0.70 [-1.06, -0.38] |
| 1 | +0.17 [+0.04, +0.31] | -0.04 [-0.19, +0.10] | -0.81 [-0.91, -0.68] | -0.87 [-0.98, -0.74] |
| 2 | +0.50 [+0.38, +0.64] | +0.56 [+0.43, +0.71] | -0.70 [-0.80, -0.61] | -0.77 [-0.87, -0.65] |
| 3 | +0.68 [+0.56, +0.82] | +0.74 [+0.59, +0.87] | -0.61 [-0.72, -0.53] | -0.60 [-0.71, -0.51] |
| 4 | +0.90 [+0.76, +1.04] | +0.74 [+0.60, +0.88] | -0.55 [-0.63, -0.46] | -0.56 [-0.65, -0.47] |
| 5 | +0.83 [+0.71, +0.95] | +1.05 [+0.92, +1.19] | -0.41 [-0.49, -0.33] | -0.40 [-0.48, -0.32] |

Temperature scaling did not change the conclusions. Each difference moved by less than 0.2 points from its unscaled value, and the same intervals include zero as before (also at 30% equal use). With frozen thresholds, the window still used model 2 much less and answered fewer images under corruption. Full values are in [results/](results/).

## 4. Discussion

- **At equal cost, the window helped.** This matches the idea in Xia & Bouganis: the second model is most useful where the answer/abstain decision is close. Here it held for corrupted images too.
- **With frozen thresholds, the comparison changes.** Corruption lowers confidence. The single-threshold rule then escalates up to about half of all images, while the window escalates about a third. Its higher error there comes with a lower cost, so it is a trade-off and not a like-for-like loss.
- **Fixed thresholds do not transfer.** Coverage fell from about 80% to below 52% at severity 5, while error among answered images rose above 50%. Abstaining more did not keep the system reliable.
- **The differences between gates are small** compared with the effect of corruption itself.

## 5. Training and validation gap

The models fit the training data almost perfectly (99.97% for seed 42) but reach about 75% on validation images (75.16% to 75.60% across the four seeds). Test accuracy of the four models (74.68% to 75.23%) is close to validation accuracy, so the validation figures were not misleadingly high. The likely cause is that the network has enough capacity to memorise 40,000 images with only crop and flip augmentation. **This was not tested.** Stronger augmentation or regularisation might narrow the gap and could change the gating results.

## 6. Limitations

- One architecture and one dataset family, at 32×32 pixels.
- Both model pairs are evaluated on the same test images. The intervals cover image sampling only.
- Two model pairs show repetition, not the full variation between training runs.
- CIFAR-100-C corruptions are synthetic.
- Equal-use thresholds need a batch of unlabelled images from the current condition.
- Both stages cost the same here; a small first model and large second model may behave differently.

**Planned but not done:** latency and FLOP measurements; a definition and measurement of "escalation aim".

## 7. Reproducing the results

Windows PowerShell, from the repository root:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch torchvision
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install -e .
.venv\Scripts\python -m pytest tests -q
```

1. Train each model on a GPU (for example Google Colab): `python experiments/baseline/train_resnet18.py --seed 42`, then seeds 43, 44 and 45.
2. Download `CIFAR-100-C.tar` from Zenodo record 3555552 (MD5 `11f0ed0f1191edbf9fa23466ae6021d3`) and unpack it to `datasets/raw/CIFAR-100-C`.
3. For each pair, run in order: `experiments/cascade/run_gating.py`, `experiments/corruptions/run_test_evaluation.py`, `experiments/corruptions/analyze_gating.py`. Use `--stage1` and `--stage2` for the checkpoints; give pair B its own output folders (the summary and figure scripts expect `E05_test_evaluation` and `E05_pair_b` under `experiments/corruptions/outputs/`). `run_gating.py` requires each checkpoint's SHA-256 to be listed in `research/research_log.md`.
4. Run `experiments/corruptions/summarize_secondary.py`, `experiments/corruptions/run_temperature_gating.py` and `experiments/figures/make_figures.py`.

Trained checkpoints are not in the repository, so retrained models will give close but not identical numbers. Summary results are in [results/](results/), and every run is recorded in [research_log.md](../research/research_log.md).

## References

- Xia, G. and Bouganis, C.-S. (2023). Window-Based Early-Exit Cascades for Uncertainty Estimation. ICCV. https://doi.org/10.1109/ICCV51070.2023.01593
- Hendrycks, D. and Dietterich, T. (2019). Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR. https://arxiv.org/abs/1903.12261
- Guo, C. et al. (2017). On Calibration of Modern Neural Networks. ICML. https://arxiv.org/abs/1706.04599
- Geifman, Y. and El-Yaniv, R. (2017). Selective Classification for Deep Neural Networks. https://arxiv.org/abs/1705.08500
- Ovadia, Y. et al. (2019). Can You Trust Your Model's Uncertainty? NeurIPS. https://arxiv.org/abs/1906.02530
