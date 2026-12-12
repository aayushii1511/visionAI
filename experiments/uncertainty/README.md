# experiments/uncertainty/

**Goal:** Use the saved logits to compute confidence scores (MSP, temperature-scaled MSP) and to evaluate **cascade gating**:
- single-threshold gating (accept / escalate)
- window-based gating (accept / escalate / abstain)

Both are evaluated on clean and CIFAR-100-C data, with thresholds (and the temperature) chosen on the clean **calibration split** only (5,000 images, fingerprint `422688e1127aead3`). Metrics: coverage, selective risk, escalation rate, abstention rate and computational cost.

Covers experiment-plan Phases 7–8. Addresses **RQ2–RQ4**.

## Status

Not started. It depends on the baseline, the second-stage model and the corruption evaluation.
