# datasets/

Local storage for datasets. **Dataset files are never committed to Git**: `.gitignore` excludes `datasets/raw/*`, `datasets/processed/*`, `*.tar`, `*.tar.gz` and `*.npy`.

| Folder | Contents |
|--------|----------|
| `raw/` | Original downloaded datasets, unmodified |
| `processed/` | Any derived/preprocessed versions (none so far) |

The data folder is set by `paths.data_dir` in `configs/default.yaml` (default `datasets/raw`, relative to the project root). Override it per machine with the scripts' `--data-dir` option. No environment variable is read.

Facts below were checked on the official pages on 2026-12-13. Anything those pages do not state is marked **(not stated; verify after download)**.

---

## CIFAR-100 (training, validation, clean test)

| | |
|---|---|
| Official page | https://www.cs.toronto.edu/~kriz/cifar.html (currently redirects to `cave.cs.toronto.edu/kriz/cifar.html`) |
| Creators | Alex Krizhevsky, Vinod Nair, Geoffrey Hinton |
| Content | 100 classes grouped into 20 superclasses; 500 training and 100 test images per class (50,000 / 10,000); 32×32 colour images. Each image has a "fine" (class) and a "coarse" (superclass) label. This project uses the fine labels. |
| File | `cifar-100-python.tar.gz`, 161 MB, md5 `eb9058c3a382ffc7106e4002c42a8d85` |
| License / terms | **No license is stated on the official page.** The page asks users to cite the tech report: Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, 2009. |
| Status | ✅ Downloaded on the local laptop and verified (md5 and torchvision integrity check, 2026-12-13). On Colab it is downloaded again in every new runtime. |

**Download: automatic.** The first script that builds the loaders (`inspect_cifar100_data.py` or `train_resnet18.py`) downloads the archive through `torchvision.datasets.CIFAR100`. torchvision checks the md5, extracts the archive, and skips the download if valid files already exist. An incomplete download is detected by the md5 check and downloaded again from the start (torchvision cannot resume downloads).

**Expected layout:**

```
datasets/raw/
├── cifar-100-python.tar.gz
└── cifar-100-python/
    ├── train      (50,000 training images, pickled)
    ├── test       (10,000 test images, pickled)
    ├── meta       (class names)
    └── file.txt~  (empty file that is part of the official archive)
```

**How this project splits it** (methodology §4): the 50,000 official training images are split in two seeded steps.

| Split | Size | How | Fingerprint | Job |
|-------|------|-----|-------------|-----|
| Validation | 5,000 | step 1: permutation of all 50,000, seed `experiment.seed` = 42 | `54dfa5a1851a7a2a` | best-checkpoint selection |
| Calibration | 5,000 | step 2: permutation of the remaining 45,000, seed `data.calibration_seed` = 2026 | `422688e1127aead3` | temperature scaling, gate thresholds |
| Train | 40,000 | the rest | `78ce313d80205269` | gradient-based training |

The three splits never overlap and together cover all 50,000 images. The 10,000 official test images are kept separate and used for final reporting only. No split is stored on disk: the indices are recomputed from the seeds every time, and the fingerprints prove they are the same.

**Check the local copy (PowerShell):**

```powershell
.\.venv\Scripts\python.exe -c "from torchvision.datasets import CIFAR100; print(CIFAR100('datasets/raw', train=True, download=False)._check_integrity())"
```

Expected output: `True`.

---

## CIFAR-100-C (corruption evaluation only)

| | |
|---|---|
| Paper | Dan Hendrycks and Thomas Dietterich, *Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*, ICLR 2019 |
| Linked from | https://github.com/hendrycks/robustness (README: "[CIFAR-100-C](https://zenodo.org/record/3555552)") |
| Official download | Zenodo record https://zenodo.org/records/3555552, DOI `10.5281/zenodo.3555552` |
| File | `CIFAR-100-C.tar`, 2.9 GB, md5 `11f0ed0f1191edbf9fa23466ae6021d3` |
| License | Creative Commons Attribution 4.0 International (CC BY 4.0), as shown on the Zenodo record. Attribution: cite the paper above. (The code repository itself is Apache-2.0.) |
| Status | ⏳ **Not downloaded.** The loader is **not implemented yet**. |

**Content, as described on the Zenodo record:** *"the first 10,000 images in each .npy are the test set images corrupted at severity 1, and the last 10,000 images are the test set images corrupted at severity five. labels.npy is the label file for all other image files."*

What this implies, to be **checked after download**:
- The images are corrupted versions of the CIFAR-100 **test** set, so they must never be used for training or tuning.
- Each `.npy` file presumably holds one corruption type with five consecutive blocks of 10,000 images (severities 1–5). The record does not state the number of images per file, the list of corruption types, the array shape or the dtype.
- The name of the top-level folder inside the tar is **not stated**.

**Manual download steps (when Phase 4 starts):**
1. Open the Zenodo record above and download `CIFAR-100-C.tar` (2.9 GB). Plan for roughly twice that in free disk space while extracting.
2. Verify the checksum before extracting:
   ```powershell
   Get-FileHash .\CIFAR-100-C.tar -Algorithm MD5    # expect 11F0ED0F1191EDBF9FA23466AE6021D3
   ```
   On Colab/Linux: `md5sum CIFAR-100-C.tar`.
3. Extract into `datasets/raw/`:
   ```powershell
   tar -xf .\CIFAR-100-C.tar -C datasets\raw
   ```
4. Record the extracted folder name, the list of `.npy` files and each array's shape in `research/research_log.md`. The loader will be written against what is actually in the archive.

Expected location (folder name to be confirmed): `datasets/raw/CIFAR-100-C/` containing one `.npy` per corruption plus `labels.npy`.

On Colab, copy the tar to Google Drive once and extract it to `/content` in each runtime, rather than downloading 2.9 GB every time.

---

## Notes

- **Cite the right arXiv ID.** The GitHub README links the paper to arXiv 1903.12261, while the Zenodo description links arXiv 1807.01697. Check which one corresponds to the version you cite (the ICLR 2019 paper).
- **Keep data out of cloud folders.** Avoid cloud-synced folders such as OneDrive for the dataset folder.
- **Log every download.** Write down the download date, source and checksum for each dataset in `research/research_log.md`.
- **Not in scope:** CIFAR-10 and CIFAR-10-C are not used in the confirmed scope.
