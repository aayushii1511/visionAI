# Setup Guide

> **Status: PENDING.** Nothing has been checked or installed yet. Fill in the "Verified" column as each step is completed.

## 1. Environment Record

| Item | Verified value | Date checked |
|------|----------------|--------------|
| Operating system | Windows 11 (reported) | |
| Python version | 3.14.3 detected (check PyTorch supports it before creating the venv) | 2026-12-03 |
| GPU model | *pending* | |
| NVIDIA driver version | *pending* | |
| CUDA version supported by driver | *pending* | |
| PyTorch version | *pending* | |
| torchvision version | *pending* | |

## 2. Planned Steps (do not run until reviewed)

### Step 1: Check Python
```powershell
python --version
```
Prints the installed Python version. If you get an error, Python isn't installed or isn't on your PATH.

### Step 2: Check the GPU and driver
```powershell
nvidia-smi
```
Shows your NVIDIA GPU model, driver version, and the **highest CUDA version the driver supports** (top-right). This decides which PyTorch build to install.

### Step 3: Create a virtual environment *(pending)*
A virtual environment is a private folder of Python packages just for this project, so it can't clash with other projects.
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
The `.venv` folder is already in `.gitignore`.

### Step 4: Install PyTorch *(pending)*
Use the exact command generated at https://pytorch.org/get-started/locally/ for your OS, pip, and the CUDA version from Step 2. Record the versions in the table above.

### Step 5: Install the other dependencies *(pending)*
```powershell
pip install -r requirements.txt
pip install -e .
```
The second command makes `import visiontrust` work everywhere (see `pyproject.toml`).

### Step 6: Smoke test *(pending)*
```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import visiontrust; print(visiontrust.__version__)"
pytest
```

## 3. Known Considerations

- **OneDrive:** The project currently lives inside OneDrive. Large datasets (CIFAR-10-C is several GB) and virtual environments (thousands of small files) can sync slowly or get locked. Consider moving the project to a non-synced folder (e.g. `C:\dev\VisionTrust-AI`) before Step 3.
- **Windows DataLoader:** On Windows, PyTorch `DataLoader` with `num_workers > 0` requires the training code to be inside an `if __name__ == "__main__":` block.
- **PowerShell execution policy:** If `Activate.ps1` is blocked, you may need to allow local scripts for your user. Ask before changing system settings.
