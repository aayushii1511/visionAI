# visiontrust.calibration

Methods that adjust predicted probabilities so that **confidence matches accuracy**. For example, among predictions made with 80% confidence, about 80% should be correct.

## Contents

`temperature.py`: temperature scaling. One number *T* divides the logits before softmax. It is fitted on the **calibration split** only (5,000 images, fingerprint `422688e1127aead3`), never on validation or test data.

Calibration *metrics* (ECE, Brier score) are in `visiontrust.evaluation`.
