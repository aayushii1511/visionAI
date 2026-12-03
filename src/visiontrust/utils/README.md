# visiontrust.utils

Small helpers that other modules share.

## Planned contents (not implemented)

- **Seeding**: set random seeds for Python, NumPy and PyTorch in one call, for reproducibility.
- **Config loading**: read the YAML files in `configs/`.
- **Paths**: build file paths with `pathlib` relative to the project root, never hard-coded.
- **Logging**: set up Python's `logging` module so library code logs messages instead of using `print`.
- **Device selection**: choose GPU or CPU from the config (`device: auto`).
