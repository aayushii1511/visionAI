# datasets/

Local storage for datasets. **Dataset files are never committed to Git** (see `.gitignore`).

| Folder | Contents |
|--------|----------|
| `raw/` | Original downloaded datasets, unmodified |
| `processed/` | Any derived/preprocessed versions (if needed) |

## Planned datasets (not downloaded yet)

| Dataset | Description | Source |
|---------|-------------|--------|
| CIFAR-10 | 60k 32×32 colour images, 10 classes (50k train / 10k test) | Via `torchvision.datasets.CIFAR10` |
| CIFAR-100 | Same format, 100 classes | Via `torchvision.datasets.CIFAR100` |
| CIFAR-10-C | CIFAR-10 test set with common corruptions at 5 severity levels | Released by Hendrycks & Dietterich (2019). **Find the official download link and license in the original paper/repository before downloading.** |

## Notes

- CIFAR-10-C is several GB. Make sure there is enough disk space, and keep it out of cloud-synced folders such as OneDrive if possible.
- Write down the download date and source for each dataset in `research/research_log.md`.
- The data path can be overridden per machine with `VISIONTRUST_DATA_DIR` (see `.env.example`).
