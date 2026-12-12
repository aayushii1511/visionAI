# Literature Review

> **Status:** Template. **No papers have been reviewed yet.**
>
> **Integrity rules**
> - Only add a paper after you have actually opened it (at least the abstract, method and results).
> - Copy bibliographic details from the paper itself or its official venue page (not from memory or an AI summary).
> - Never fill in "Key Findings" from anything other than the paper.
> - Keep a BibTeX entry for every paper you cite (planned: `research/references.bib`).

---

## 0. Starting Points to Verify

These are widely cited works in this area, listed **only as reading leads**. Their details below are from memory and **must be checked** against the actual papers before they are used. Nothing about their findings is recorded here on purpose. Fill that in from your own reading.

| # | Title (verify) | Authors (verify) | Year / Venue (verify) | Area | Read? |
|---|----------------|------------------|-----------------------|------|-------|
| 1 | A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks | Hendrycks & Gimpel | 2017, ICLR | Error detection / MSP | ☐ |
| 2 | On Calibration of Modern Neural Networks | Guo, Pleiss, Sun & Weinberger | 2017, ICML | Calibration / temperature scaling | ☐ |
| 3 | Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning | Gal & Ghahramani | 2016, ICML | MC Dropout | ☐ |
| 4 | Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles | Lakshminarayanan, Pritzel & Blundell | 2017, NeurIPS | Deep Ensembles | ☐ |
| 5 | Benchmarking Neural Network Robustness to Common Corruptions and Perturbations | Hendrycks & Dietterich | 2019, ICLR | CIFAR-10-C / CIFAR-100-C / corruptions | ☐ |
| 6 | Can You Trust Your Model's Uncertainty? Evaluating Predictive Uncertainty Under Dataset Shift | Ovadia et al. | 2019, NeurIPS | **Likely closest related work** | ☐ |
| 7 | Selective Classification for Deep Neural Networks | Geifman & El-Yaniv | 2017, NeurIPS | Risk–coverage | ☐ |
| 8 | Revisiting the Calibration of Modern Neural Networks | Minderer et al. | 2021, NeurIPS | Architecture vs. calibration | ☐ |
| 9 | Obtaining Well Calibrated Probabilities Using Bayesian Binning | Naeini, Cooper & Hauskrecht | 2015, AAAI | Origin of ECE | ☐ |

> ⚠️ **Missing: the work being replicated.** The project is a replication-and-extension study of uncertainty-based cascades with window-based gating and abstention (see `methodology.md` §0). The paper(s) that define these rules have **not been identified yet**. Find them, read them and add them here first. They decide the exact gating rules and the definition of "escalation aim". No entry is added from memory.
>
> ⚠️ **Read #6 early.** It appears to study uncertainty methods under dataset shift, including corrupted image benchmarks, which overlaps heavily with RQ1–RQ2. How much it overlaps decides where VisionTrust AI can make a distinct contribution.

---

## 1. Foundational Work on Uncertainty Estimation

*Key concepts to understand: aleatoric vs. epistemic uncertainty; Bayesian approximations; ensembles.*

| Paper | Year | Problem | Method | Dataset | Key Findings | Limitations | Relevance to VisionTrust AI |
|-------|------|---------|--------|---------|--------------|-------------|-----------------------------|
| | | | | | | | |

**Notes:**

## 2. Model Calibration

*Key concepts to understand: reliability diagrams; ECE and its estimation issues; temperature scaling; Brier score.*

| Paper | Year | Problem | Method | Dataset | Key Findings | Limitations | Relevance to VisionTrust AI |
|-------|------|---------|--------|---------|--------------|-------------|-----------------------------|
| | | | | | | | |

**Notes:**

## 3. Distribution Shift

*Key concepts to understand: covariate shift; in-distribution vs. out-of-distribution; the difference between corruption shift and OOD detection.*

| Paper | Year | Problem | Method | Dataset | Key Findings | Limitations | Relevance to VisionTrust AI |
|-------|------|---------|--------|---------|--------------|-------------|-----------------------------|
| | | | | | | | |

**Notes:**

## 4. Image Corruption Robustness

*Key concepts to understand: corruption types and severities; mean corruption error; CIFAR-10-C and CIFAR-100-C construction.*

| Paper | Year | Problem | Method | Dataset | Key Findings | Limitations | Relevance to VisionTrust AI |
|-------|------|---------|--------|---------|--------------|-------------|-----------------------------|
| | | | | | | | |

**Notes:**

## 5. Error Detection (Misclassification Detection)

*Key concepts to understand: AUROC for correct vs. incorrect; selective classification; risk–coverage curves and AURC.*

| Paper | Year | Problem | Method | Dataset | Key Findings | Limitations | Relevance to VisionTrust AI |
|-------|------|---------|--------|---------|--------------|-------------|-----------------------------|
| | | | | | | | |

**Notes:**

## 6. Compute-Efficient Uncertainty Estimation

*Key concepts to understand: single-pass / deterministic uncertainty methods; efficient ensembles; the cost of multi-pass inference.*

| Paper | Year | Problem | Method | Dataset | Key Findings | Limitations | Relevance to VisionTrust AI |
|-------|------|---------|--------|---------|--------------|-------------|-----------------------------|
| | | | | | | | |

**Notes:**

---

## 7. Closest Related Work

For each of the 2–5 closest papers, write a short comparison:

| Aspect | Closest paper A | Closest paper B | VisionTrust AI (planned) |
|--------|-----------------|-----------------|--------------------------|
| Datasets | | | CIFAR-100, CIFAR-100-C |
| Architectures | | | ResNet-18 (CIFAR stem) first stage; second stage to be decided |
| Confidence scores | | | MSP, temperature-scaled MSP (MC Dropout / ensembles optional) |
| Gating rules | | | Single-threshold vs. window-based (accept / escalate / abstain) |
| Metrics | | | Accuracy, ECE, Brier, coverage, selective risk, escalation rate, AUROC |
| Compute cost measured? | | | Yes: latency, expected cascade cost |

## 8. Research Gaps

List gaps **only when they are backed by the papers above** (cite which ones).

| Gap | Evidence (which papers, what they omit) | Can VisionTrust AI address it realistically? |
|-----|-----------------------------------------|----------------------------------------------|
| | | |

## 9. Research Novelty Assessment

> **Current assessment: NOT ESTABLISHED.** Do not claim novelty until this section is filled in.

Answer honestly once the review is done:

1. Has the exact combination (datasets × models × methods × compute metrics) already been studied?
2. If so, is this project a **replication**, an **extension** (new models, methods or metrics), or a **new analysis** of known trade-offs?
3. What, specifically, would a reader learn from this project that they could not learn from the closest paper?
4. Is that contribution worth reporting at the planned scale (student compute budget)?

**Conclusion:** *(to be written)*

---

## Search Log

Record searches so the review can be reproduced.

| Date | Database (e.g. Google Scholar, arXiv, Semantic Scholar) | Query | # results skimmed | # papers added |
|------|------------------------------------------------------|-------|-------------------|----------------|
| | | | | |
