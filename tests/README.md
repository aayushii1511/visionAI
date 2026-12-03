# tests/

Automated tests, run with `pytest` (after the environment is set up).

**Why test a research project?** If a metric such as ECE or AUROC is computed wrongly, every conclusion built on it is wrong. Small tests with hand-checked answers catch these bugs early. For example, a perfectly calibrated toy example should give ECE = 0.

## Conventions

- Test files are named `test_<module>.py`, e.g. `test_calibration_metrics.py`.
- Run all tests from the project root with `pytest`.
- `pyproject.toml` already tells pytest where to find the `visiontrust` package.

**No tests exist yet.**
