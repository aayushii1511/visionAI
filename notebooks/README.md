# notebooks/

Jupyter notebooks for **exploration and visualisation only**, such as looking at sample images or quickly plotting a result.

## Rules

- Reusable logic (metrics, models, data loading) goes in `src/visiontrust/`, **not** in notebooks. Notebooks should import from the package.
- Name notebooks with a number and topic: `01_explore_cifar100.ipynb`, `02_inspect_corruptions.ipynb`.
- Clear large outputs before committing, so the repository stays small.
- Final, reported results must come from scripts in `experiments/`, not from notebook cells that were run in an unknown order.
