# configs/

YAML configuration files for experiments.

**Why configs?** Hyperparameters, paths and dataset choices live here instead of in Python code. Then:
- you can run a new experiment without editing source code,
- every result can be traced back to the exact settings that produced it,
- results are easier to reproduce.

## Files

| File | Purpose |
|------|---------|
| `default.yaml` | Baseline settings. **All values are provisional** until the baseline experiment is run. |

## Conventions (planned)

- Create one YAML file per experiment variant (e.g. `mobilenetv3_cifar10.yaml`) and override only what changes.
- Copy the config used for each run into that run's output folder, so results always carry their settings.
- Never put secrets in config files.
