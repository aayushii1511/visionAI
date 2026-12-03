# visiontrust.calibration

Methods that adjust predicted probabilities so that **confidence matches accuracy**. For example, among predictions made with 80% confidence, about 80% should be correct.

## Planned methods (not implemented)

- **Temperature Scaling**: divide the logits by a single learned number *T* before softmax. *T* is fitted on a **held-out validation set**, never on the test set.

## Note

Calibration *metrics* (ECE, Brier score) belong in `visiontrust.evaluation`. This folder only holds methods that *change* the probabilities.
