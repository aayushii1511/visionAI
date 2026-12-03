# visiontrust.evaluation

Functions that measure how good a model and its uncertainty estimates are.

## Planned metrics (not implemented)

| Group | Metrics |
|-------|---------|
| Classification | Accuracy, Precision, Recall, F1 (macro-averaged across classes, provisional) |
| Calibration | Expected Calibration Error (ECE), Brier Score, reliability diagrams |
| Error detection | AUROC for separating correct from incorrect predictions, Risk–Coverage curves (and the area under them) |
| Efficiency | Inference latency, throughput, peak GPU memory, parameter count |

## Notes

- Each metric should have a unit test with a hand-checked answer (see `tests/`).
- Where possible, check implementations against a trusted library (e.g. scikit-learn's `roc_auc_score`).
