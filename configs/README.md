# configs/

YAML configuration files for experiments.

**Why configs?** Hyperparameters, paths and dataset choices live here instead of in Python code. Then:
- you can run a new experiment without editing source code,
- every result can be traced back to the exact settings that produced it,
- results are easier to reproduce.

## Files

| File | Purpose |
|------|---------|
| `default.yaml` | Baseline settings for ResNet-18 on CIFAR-100. The baseline recipe was confirmed on 2026-12-13 (see `research/methodology.md` §3). Read by the scripts in `experiments/baseline/`. |

## Conventions

- Each training run automatically saves the config it used (including command-line overrides) as `config.yaml` in its run folder, so results always carry their settings. *(implemented)*
- For a new experiment variant (e.g. the second-stage model), create a new YAML file instead of editing `default.yaml`. *(planned)*
- Never put secrets in config files.
