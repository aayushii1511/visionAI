# Research Log

A running record of experiments and decisions, newest entry at the **top**. Write entries *during or right after* the work, not from memory days later.

**Experiment ID format:** `E<number>-<short-name>-<seed>`, e.g. `E02-baseline-resnet18-seed42`.
Non-experiment entries (decisions, setup, reading) can use `NOTE-<number>`.

---

## Template (copy this block for each new entry)

```markdown
### <Experiment ID>: <short title>

- **Date:** YYYY-MM-DD
- **Experiment ID:**
- **Objective:** What question is this run trying to answer?
- **Configuration:** Config file path + any overrides (seed, epochs, lr, ...). Git commit hash if available.
- **Dataset and model:** e.g. CIFAR-10 (train 45k / val 5k), ResNet-18 (CIFAR variant), from scratch
- **Environment:** GPU, PyTorch version (only if it differs from the last entry)
- **Results:** Key numbers + path to the results folder. Only numbers produced by code.
- **Observations:** What you noticed; anything surprising.
- **Problems:** Bugs, crashes, doubts about correctness.
- **Next steps:** What to do next, and why.
```

---

## Entries

### NOTE-001: Project initialisation

- **Date:** 2026-12-02
- **Experiment ID:** NOTE-001
- **Objective:** Set up the repository structure and research documentation.
- **Configuration:** N/A
- **Dataset and model:** N/A
- **Results:** No experiments run.
- **Observations:** Created the folder structure, README, research templates, provisional config, `pyproject.toml` and `tests/`. Project root is the existing Git repository folder.
- **Problems:** Environment not verified yet. Project folder is inside OneDrive, which may cause trouble with large datasets and virtual environments.
- **Next steps:** Verify Python and GPU; decide whether to move the project out of OneDrive; start the literature review.
