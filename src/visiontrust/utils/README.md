# visiontrust.utils

Small helpers that other modules share.

## Implemented

- **Seeding** (`seed.py`): `set_seed(seed, deterministic)` seeds Python, NumPy and PyTorch, and optionally turns on deterministic PyTorch/cuDNN algorithms.
- **Config loading** (`config.py`): `load_config(path)` reads a YAML file from `configs/`.
- **Device selection** (`device.py`): `resolve_device("auto" | "cpu" | "cuda")`.

## Not implemented (not needed so far)

- **Paths**: build file paths with `pathlib` relative to the project root, never hard-coded.
- **Logging**: set up Python's `logging` module so library code logs messages instead of using `print`.
