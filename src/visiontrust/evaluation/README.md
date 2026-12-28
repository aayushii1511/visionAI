# visiontrust.evaluation

Functions that measure how good a model and its uncertainty estimates are.

## Contents

| File | Contents |
|------|----------|
| `inference.py` | Load a checkpoint, verify split fingerprints, collect logits |
| `calibration_metrics.py` | Reliability bins, Expected Calibration Error, Brier score |
| `selective_metrics.py` | Error-detection AUROC, risk-coverage curve, AURC |
| `bootstrap.py` | Risk at a given coverage, paired bootstrap intervals |

Latency, throughput, memory, precision, recall and F1 were not measured.
