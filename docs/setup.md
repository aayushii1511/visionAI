# Setup Guide

Two environments are used:
- **Local laptop (Windows, CPU only):** development, unit tests and smoke tests.
- **Google Colab (GPU):** full training runs.

## 1. Environment Record

### Local laptop (verified 2026-12-13)

| Item | Verified value |
|------|----------------|
| Operating system | Windows 11 Home |
| CPU / GPU | Intel Core i5-1155G7, Intel Iris Xe integrated graphics, **no NVIDIA GPU** (CUDA not available) |
| RAM | 8 GB |
| Project folder | `C:\visionAI` (not in OneDrive) |
| Python (project venv `.venv`) | 3.12.10 |
| PyTorch | 2.15.0+cpu |
| torchvision | 0.29.2+cpu |
| Other packages | numpy 2.5.5, PyYAML 6.0.4, Pillow 13.0.0, pytest 9.2.0, pandas 3.1.2, matplotlib 3.11.2, seaborn 0.13.2, scikit-learn 1.9.1, tqdm 4.70.1, jupyter 1.1.1 |

Python 3.14 is also installed on the laptop, but the project uses **Python 3.12** (`.venv`). Always create or run the venv with 3.12.

### Google Colab (to be recorded at the first full run)

| Item | Value |
|------|-------|
| GPU model | *pending* |
| Python / PyTorch / torchvision / CUDA versions | *pending*: copy them from the first lines of `train.log` and from `!nvidia-smi` |

## 2. Local Installation (Windows PowerShell)

### Step 1: Create the virtual environment with Python 3.12
```powershell
cd C:\visionAI
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```
A virtual environment is a private folder of Python packages just for this project. The `.venv` folder is already in `.gitignore`. If `Activate.ps1` is blocked by the execution policy, call `.\.venv\Scripts\python.exe` directly instead of activating (all commands in this repository's docs do that).

### Step 2: Install PyTorch (CPU build on this laptop)
```powershell
pip install torch torchvision
```
On Windows, pip installs the CPU build by default. A machine with an NVIDIA GPU needs the command generated at https://pytorch.org/get-started/locally/ instead.

### Step 3: Install the other dependencies and the package
```powershell
pip install -r requirements.txt
pip install -e .
```
`pip install -e .` makes `import visiontrust` work everywhere (see `pyproject.toml`). The `-e` (editable) flag means code edits take effect without reinstalling.

### Step 4: Check the installation
```powershell
.\.venv\Scripts\python.exe -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())"
.\.venv\Scripts\python.exe -c "import visiontrust; print(visiontrust.__version__)"
.\.venv\Scripts\python.exe -m pytest tests -q
```
Expected output on the laptop:
- `2.15.0+cpu 0.29.2+cpu False`
- `0.1.0`
- `66 passed`

## 3. Google Colab

PyTorch, torchvision, NumPy and PyYAML are preinstalled on Colab, so cloning the repository and running `pip install -e .` is enough. The exact commands (Drive mount, clone, training, resume) are in [experiments/baseline/README.md](../experiments/baseline/README.md).

## 4. Data and Output Locations

- **CIFAR-100** downloads automatically to `paths.data_dir` (default `datasets/raw`). See [datasets/README.md](../datasets/README.md).
- **Run outputs** go to `paths.output_dir` (default `results`).
- **Per-machine overrides** use the command-line options `--data-dir` and `--output-dir`. No environment variables are read.

## 5. Known Considerations

- **Windows DataLoader:** with `num_workers > 0`, worker processes re-import the script, so scripts must start inside `if __name__ == "__main__":` (all scripts in `experiments/` do). Starting the workers takes a few seconds per run on Windows.
- **CPU speed:** a full CIFAR-100 epoch of ResNet-18 is far too slow on this laptop. Use the smoke-test options locally and train on Colab.
- **Pinning versions:** `requirements.txt` is not pinned yet. Pin it (e.g. from `pip freeze`) once the Colab environment is also recorded.
