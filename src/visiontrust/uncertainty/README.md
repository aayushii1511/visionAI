# visiontrust.uncertainty

Methods that turn a model's outputs into an **uncertainty score** for each prediction: a number saying how much the prediction should be trusted.

## Planned methods (to be added one at a time, not implemented)

| Method | Idea | Extra cost at inference |
|--------|------|-------------------------|
| Maximum Softmax Probability (MSP) | Confidence = highest softmax probability | None |
| Monte Carlo Dropout | Keep dropout active at test time, average several stochastic forward passes | × number of passes |
| Deep Ensembles | Train several independently initialised models and average their predictions | × number of models (training and inference) |

Other scores that could be derived from these (predictive entropy, mutual information, etc.) will be decided after the literature review.
