# Research Questions

> **Status:** v0.2 (2026-12-13). The wording below was redrafted to match the confirmed project scope. It is still preliminary and may be refined after the literature review. Record changes in the revision history at the bottom.

**Project:** *Evaluating Uncertainty-Based Cascaded Image Classification Under Corruption Shift.*

## 1. Research Motivation

Image classifiers are often deployed where compute is limited and mistakes are costly. A **cascade** uses a cheap model first and sends ("escalates") only the uncertain images to a stronger, more expensive model. It can also **abstain** on images where even a prediction is not trustworthy. The decision is made by a **gate** that reads the first model's confidence.

Gates are tuned on clean data. In deployment, images can be **corrupted** (noise, blur, weather, compression). Under such shift, accuracy usually falls, and confidence may not fall with it. A gate tuned on clean data may then accept too many wrong predictions, escalate too often, or abstain too often. This study measures how two common gating designs behave in that situation.

## 2. Research Problem

> When the confidence-based gates of a two-stage image classification cascade are tuned on clean data, how do their decisions (accept, escalate, abstain) and the resulting accuracy, calibration, selective risk, coverage and computational cost change under corruption shift? How does window-based gating compare with single-threshold gating?

This is a replication-and-extension study (see `methodology.md` §0).

## 3. Research Questions

### RQ1: Effect of corruption on confidence and calibration
*How does corruption shift (CIFAR-100-C, severities 1–5) affect the accuracy, confidence and calibration of a CIFAR-100 classifier?*

- **Measured by:** accuracy, mean confidence, ECE and Brier score per corruption type and severity, before and after temperature scaling.

### RQ2: Confidence as a gating signal
*How well do confidence scores (MSP, temperature-scaled MSP) separate correct from incorrect predictions under corruption shift?*

- **Measured by:** AUROC for correct vs. incorrect predictions and risk–coverage curves, on clean and corrupted data.

### RQ3: Window-based vs. single-threshold gating
*How do window-based gating (accept / escalate / abstain) and single-threshold gating (accept / escalate) compare in selective risk, coverage, escalation rate and computational cost on clean and corrupted data?*

- **Measured by:** accuracy, coverage, selective risk, escalation rate, abstention rate, escalation aim (definition pending, see `methodology.md` §7) and expected cost per image, compared at matched coverage or matched cost.

### RQ4: Robustness of clean-tuned gates
*Do gating thresholds chosen on clean calibration data remain suitable under corruption shift?*

- **Measured by:** how coverage, escalation rate, abstention rate and selective risk drift with corruption severity when the thresholds are held fixed.

## 4. Hypotheses to Investigate

These are **testable expectations, not claims**. Any of them may turn out to be false, and a false hypothesis is still a valid result.

| ID | Hypothesis | Related RQ |
|----|------------|-----------|
| H1 | As corruption severity increases, accuracy drops faster than mean confidence, so calibration error (ECE) increases. | RQ1 |
| H2 | Temperature scaling fitted on clean calibration data improves calibration on clean test data, but the improvement shrinks as corruption severity grows. | RQ1 |
| H3 | The ability of MSP to separate correct from incorrect predictions (AUROC) decreases as corruption severity grows. | RQ2 |
| H4 | With thresholds fixed on clean data, the selective risk of *accepted* predictions increases with corruption severity. | RQ4 |
| H5 | At matched coverage, window-based gating gives lower selective risk than single-threshold gating, and the difference changes with corruption severity. | RQ3 |

## 5. Questions That Need the Literature Review

Answer these **before** finalising the research questions:

1. **Work being replicated.** Which paper(s) define the window-based gating and abstention rules? What exactly are their decision rules, metrics (including "escalation aim") and experimental settings?
2. **Closest prior work.** Which studies already evaluate cascades, selective classification or uncertainty under corruption shift (e.g. on CIFAR-10-C/100-C)? What did they leave out?
3. **Threshold selection.** How does prior work choose gating thresholds (target coverage, cost budget, risk level)?
4. **Metric choice.** Which selective-prediction metrics are standard (selective risk, coverage, AURC)? What are the known weaknesses of ECE (binning choices, bias)?
5. **Extension.** After all of the above, what specifically does this study add (new shift setting, new comparison, new cost analysis), so it can be described honestly as an extension?

## 6. Revision History

| Date | Version | Change | Reason |
|------|---------|--------|--------|
| 2026-12-02 | 0.1 | Initial questions and hypotheses | Project initialisation |
| 2026-12-13 | 0.2.1 | RQ4 and H2: thresholds and temperature are fitted on the calibration split (methodology v0.3) | Option D adopted |
| 2026-12-13 | 0.2 | Redrafted RQ1–RQ4 and hypotheses for cascaded classification (single-threshold vs. window-based gating, abstention) on CIFAR-100 / CIFAR-100-C | Scope decisions of 2026-12-13 |
