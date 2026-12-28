# visiontrust.uncertainty

Methods that turn a model's outputs into an **uncertainty score** for each prediction: a number saying how much the prediction should be trusted.

## Contents

`msp.py`: softmax probabilities (with an optional temperature) and Maximum Softmax Probability (MSP), the confidence score used by the gates.

Monte Carlo Dropout and deep ensembles as gating scores were not studied.
