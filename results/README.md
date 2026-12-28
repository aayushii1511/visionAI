# results/

Generated experiment outputs such as metric tables (CSV/JSON), saved predictions and run configs.

- **Contents are not committed to Git** (only this README is). They can be regenerated from code + config.
- Planned layout: one subfolder per run, e.g. `results/<experiment_id>/` holding `config.yaml`, `metrics.json`, etc.
- Every run here must have a matching entry in `research/research_log.md`.

Experiment scripts write to `experiments/**/outputs/` (also not committed). The committed result summaries are in `docs/results/`.
