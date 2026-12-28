# tests/

Automated tests, run with `pytest`.

**Why test a research project?** If a metric such as ECE or AUROC is computed wrongly, every conclusion built on it is wrong. Small tests with hand-checked answers catch these bugs early. For example, a perfectly calibrated toy example should give ECE = 0.

## Test files

| File | Tests | Covers |
|------|------:|--------|
| `test_cifar_data.py` | 34 | CIFAR-100 loaders and the 40k/5k/5k/10k split: sizes, no overlap, full coverage, determinism, **unchanged validation indices and recorded fingerprints**, transforms, shuffling, `pin_memory`, `resolve_device` |
| `test_models.py` | 10 | ResNet-18 CIFAR stem, 11,220,132 parameters, `(128, 100)` logits on CPU, seeded init, `build_model` from the config |
| `test_training.py` | 20 | Epoch metrics, one train/validation epoch, SGD + cosine from the config, checkpoint save/load, CSV output, best-checkpoint selection, resume after interruption, seeding |
| `test_temperature_gating.py` | 1 | The temperature-scaled gating script and its check against earlier results |
| `test_train_script.py` | 2 | `fit()` only accepts train/val loaders; the real training script runs end to end without ever iterating the calibration or test loaders |
| `test_bootstrap.py` | 5 | Risk at a given coverage and paired bootstrap intervals |
| `test_calibration.py` | 11 | Softmax, MSP and temperature scaling |
| `test_calibration_metrics.py` | 15 | Reliability bins, ECE and Brier score |
| `test_corruptions.py` | 3 | CIFAR-100-C loader and preprocessing |
| `test_gating.py` | 7 | Single-threshold and window gates |
| `test_inference.py` | 6 | Checkpoint loading, logit collection and split fingerprint checks |
| `test_selective_metrics.py` | 6 | Error-detection AUROC, risk-coverage curve and AURC |
| `test_split_seed.py` | 2 | The data split does not change with the training seed |

**No test downloads CIFAR-100.** Data tests replace the dataset with a fake one of the same size; training tests use small random tensors. The full suite has 122 tests.

**If a fingerprint test fails**, the data split has changed, e.g. because of a different PyTorch version or an edited split function. Do not just update the expected value: find out why first, because every result depends on the split.

## Running

From the project root (Windows PowerShell):

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q          # all tests
.\.venv\Scripts\python.exe -m pytest tests -v          # one line per test
.\.venv\Scripts\python.exe -m pytest tests\test_training.py -v   # one file
```

On Colab/Linux: `python -m pytest tests -q`.

## Conventions

- Test files are named `test_<module>.py`.
- `pyproject.toml` tells pytest where to find the `visiontrust` package, so tests work even before `pip install -e .`.
- Use small synthetic data; never download datasets or pretrained weights in tests.
