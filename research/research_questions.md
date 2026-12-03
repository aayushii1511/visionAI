# Research Questions

> **Status:** Preliminary (v0.1). These questions will be refined after the literature review. Changes should be recorded in the revision history at the bottom.

## 1. Research Motivation

Modern deep image classifiers can be highly accurate on data that looks like their training set. Their reported confidence, however, does not always reflect how likely they are to be correct. This matters most under **distribution shift**, when deployment images differ from the training images because of noise, blur, weather, compression or other common corruptions. In these conditions accuracy usually falls. The open question is whether the model's *confidence* falls with it, giving a usable warning signal.

Uncertainty estimation methods try to provide that signal. They range from essentially free (reading off the softmax probability) to expensive (training and running several models). Lightweight architectures are attractive when compute is limited, but it is unclear whether choosing a smaller model or a cheaper uncertainty method costs much in reliability.

## 2. Research Problem

> For image classifiers under common visual corruptions, how do accuracy, confidence, calibration and the ability to detect errors change, and how do these properties trade off against computational cost across uncertainty methods and model sizes?

## 3. Research Questions

### RQ1: Effect of corruption on confidence and calibration
*How does image corruption affect the predictive confidence and calibration of deep learning image classifiers?*

- **Measured by:** accuracy, mean confidence, ECE and Brier score at each corruption type and severity level.

### RQ2: Error detection under shift
*Which uncertainty estimation techniques are most effective at identifying incorrect predictions under distribution shift?*

- **Measured by:** AUROC for separating correct from incorrect predictions, and risk–coverage curves, on clean and corrupted data.

### RQ3: Lightweight vs. larger models
*How do lightweight models compare with larger models in terms of accuracy, uncertainty quality, and computational efficiency?*

- **Measured by:** RQ1/RQ2 metrics plus parameter count, inference latency and peak memory, compared across architectures.

### RQ4: Cost vs. reliability trade-off
*What trade-offs exist between computational cost and reliable uncertainty estimation?*

- **Measured by:** uncertainty quality (e.g. AUROC, ECE) plotted against inference cost (time, memory, number of forward passes).

## 4. Hypotheses to Investigate

These are **testable expectations, not claims**. Any of them may turn out to be false, and a false hypothesis is still a valid result.

| ID | Hypothesis | Related RQ |
|----|------------|-----------|
| H1 | As corruption severity increases, accuracy drops faster than mean confidence, so calibration error (ECE) increases. | RQ1 |
| H2 | Temperature scaling fitted on clean validation data improves calibration on clean test data, but the improvement shrinks as corruption severity grows. | RQ1, RQ2 |
| H3 | Methods that combine several predictions (MC Dropout, Deep Ensembles) detect errors better than MSP under corruption. | RQ2 |
| H4 | The gain in uncertainty quality from multi-pass methods does not grow in proportion to their extra computational cost. | RQ4 |
| H5 | The ranking of uncertainty methods is not the same for lightweight and larger architectures. | RQ3 |

## 5. Questions That Need the Literature Review

Answer these **before** finalising the research questions or making any contribution claim:

1. **Closest prior work.** Which existing studies already benchmark uncertainty methods under corruption/dataset shift (including CIFAR-10-C)? What did they find, and what did they leave out?
2. **Compute-awareness.** Has prior work explicitly measured uncertainty quality against *inference cost* (time, memory, forward passes), particularly for lightweight models such as MobileNetV3?
3. **Architecture effects.** What is known about how architecture family and model size affect calibration?
4. **Metric choice.** Which error-detection and selective-prediction metrics are standard (AUROC, AURC, etc.)? What are the known weaknesses of ECE (binning choices, bias)?
5. **Method set.** Are there cheap uncertainty methods (e.g. single-pass or deterministic ones) that should be added to make the comparison fair and current?
6. **Gap.** After all of the above, is there a specific, defensible gap that this project can fill, or should the project be framed as a replication or extension study?

## 6. Revision History

| Date | Version | Change | Reason |
|------|---------|--------|--------|
| 2026-12-02 | 0.1 | Initial questions and hypotheses | Project initialisation |
