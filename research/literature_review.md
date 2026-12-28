# Literature Review

Searched 2026-12-28. Unless marked "(not read in full)", the methods and results of a paper were read through an automatic summary of its full-text page. **Check any number against the paper itself before quoting it in a report.**

## 1. Summary

Confidence-gated cascades save computation by calling a second model only for hard inputs. Xia & Bouganis showed that for accept/reject tasks the second model is best spent on inputs near the accept/reject boundary (a *window*), not on all low-confidence inputs. Their tests used clean ImageNet and unseen-class (OOD) data, not corrupted images. Other work shows that confidence scores and fixed thresholds become unreliable under shift. This project joins the two: **how does window-based gating compare with single-threshold gating when images are corrupted?**

## 2. The work being replicated

[Xia & Bouganis 2023](https://doi.org/10.1109/ICCV51070.2023.01593) ([arXiv](https://arxiv.org/abs/2303.08010)) cascade two independently trained ensemble members. A sample goes to the second only if its uncertainty falls in a window around the decision threshold, which is set on in-distribution validation data. The data are ImageNet-1k, with other-class datasets as OOD; the networks are EfficientNet and MobileNet-V2. The window used ±10% of samples around the threshold. They warn that shift can slow a cascade, because more samples fall inside the window, and propose re-placing the window using unlabelled test-time uncertainties. They did not test corrupted images.

## 3. Cascades and early exits under shift

[Mehra et al. 2022](https://arxiv.org/abs/2212.01562) (preprint) studied multi-exit networks on CIFAR-10-C and CIFAR-100-C. Practical exit rules fell further behind an ideal (label-using) rule than on clean data, which the authors attribute mainly to poor calibration.

[Mitra et al. 2026](https://arxiv.org/abs/2608.17711) (workshop paper) studied a small-to-large model cascade with a fixed confidence threshold of 0.7 on CIFAR-10/100 and their corrupted versions. Accuracy and routing behaviour degraded under corruption. It does not use window gating or abstention.

## 4. Fixed thresholds and selective prediction

[Geifman & El-Yaniv 2017](https://arxiv.org/abs/1705.08500) choose a confidence threshold that bounds the error on accepted inputs. The guarantee assumes test data come from the same distribution as the data used to choose it.

[Ahmad 2026](https://doi.org/10.21203/rs.3.rs-11212470/v1) (preprint, not peer reviewed) reports that a threshold chosen on clean data for 5% error gave 42–45% error at the worst CIFAR-10-C corruption.

[Liang et al. 2024](https://arxiv.org/abs/2405.05160) (not read in full) propose confidence scores for selective classification under shift. This project does not test alternative scores.

## 5. Confidence, calibration and ensembles

The maximum softmax probability separates correct from wrong predictions better than chance, although wrong predictions can still be very confident ([Hendrycks & Gimpel 2017](https://arxiv.org/abs/1610.02136)). Temperature scaling fits one number on held-out data and greatly reduced calibration error on clean test data ([Guo et al. 2017](https://arxiv.org/abs/1706.04599)). Its benefit weakens as shift grows, while deep ensembles hold up better ([Ovadia et al. 2019](https://arxiv.org/abs/1906.02530)). Ensembles average the probabilities of independently trained networks ([Lakshminarayanan et al. 2017](https://arxiv.org/abs/1612.01474)).

## 6. Corruption benchmark

[Hendrycks & Dietterich 2019](https://arxiv.org/abs/1903.12261) define common-corruption test sets with 15 main corruption types at five severities, plus four extra types. They are meant for testing, not training.

## 7. Closest work compared

| Aspect | Xia & Bouganis | Mitra et al. | This project |
|---|---|---|---|
| Data | ImageNet, unseen-class OOD | CIFAR-10/100, -C, -P | CIFAR-100, CIFAR-100-C |
| Models | Two members, same size | Small and large | Two ResNet-18s, same size |
| Gate | Window and single threshold | Single fixed threshold | Window and single threshold |
| Abstention | Yes (selective classification) | No | Yes |
| Corrupted images | No | Yes | Yes |
| Cost measured | MACs, latency | Estimated CO2 | Share of images using model 2 |

## 8. Gap and contribution

In the searches below, no paper was found that compares window-based with single-threshold gating on corrupted images. This is **not proof that none exists**; the search was short.

This project is a **replication and extension**, not a new method:

- **Replication:** window gating against single-threshold gating, at CIFAR scale.
- **Extension:** 15 corruptions at five severities; thresholds frozen on clean data compared with equal-cost thresholds; two independent model pairs.

Limits on the contribution: one architecture, one dataset family, and two pairs sharing the same test images. The equal-cost setting needs a batch of unlabelled images from the current condition, similar in spirit to the adjusted window of Xia & Bouganis.

## 9. Search log

| Date | Tool | Query |
|---|---|---|
| 2026-12-28 | Web search | Window-Based Early-Exit Cascades Xia Bouganis |
| 2026-12-28 | Web search | cascade confidence threshold under distribution shift corruption |
| 2026-12-28 | Web search | arXiv 2608.17711 Mitra cascade |
| 2026-12-28 | Web search | early-exit calibration distribution shift corrupted images |
| 2026-12-28 | Web search | Selective Prediction Under Distribution Shift: threshold transfer |

A fuller search (citations of Xia & Bouganis on Google Scholar) is still worth doing before claiming a gap.
