# experiments/corruptions/

Evaluation on the clean test set and CIFAR-100-C (severities 1 to 5).

| Script | What it does |
|--------|--------------|
| `run_test_evaluation.py` | Runs both models on every condition and applies the frozen gates |
| `analyze_gating.py` | Window versus single threshold, with bootstrap intervals |
| `run_temperature_gating.py` | The same comparison with temperature-scaled confidence |
| `summarize_secondary.py` | Writes the result summaries in `docs/results/` |

Commands are in the [main README](../../README.md). Results are in [docs/report.md](../../docs/report.md).
