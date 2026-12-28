"""Collect the secondary results of methodology 9.1 from the saved metrics.

Run from the project root (no models are run; only saved JSON files are read):

    python experiments/corruptions/summarize_secondary.py

For each model pair it averages, over the 15 standard corruptions at each
severity (severity 0 = clean) and separately over the 4 extra corruptions:
calibration and error-detection metrics of every predictor, and the cascade
results in the forward and reverse model order.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from visiontrust.data.corruptions import EXTRA_CORRUPTIONS, MAIN_CORRUPTIONS

PAIRS = {"a": "E05_test_evaluation", "b": "E05_pair_b"}


def average(records: list[dict]) -> dict:
    """Mean of every number in a list of identically shaped nested dictionaries."""
    return {
        key: average([r[key] for r in records])
        if isinstance(records[0][key], dict)
        else sum(r[key] for r in records) / len(records)
        for key in records[0]
    }


def summarize_pair(metrics_dir: Path) -> dict:
    """``{"main": {severity: ...}, "extra": {severity: ...}}`` for one model pair."""

    def load(name: str) -> dict:
        path = metrics_dir / f"{name}.json"
        if not path.is_file():
            raise SystemExit(f"STOP: missing {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    main = {"0": average([load("clean")])}
    extra = {}
    for severity in range(1, 6):
        main[str(severity)] = average([load(f"{c}_{severity}") for c in MAIN_CORRUPTIONS])
        extra[str(severity)] = average([load(f"{c}_{severity}") for c in EXTRA_CORRUPTIONS])
    return {"main": main, "extra": extra}


def print_tables(pair: str, summary: dict) -> None:
    print(f"\n===== PAIR {pair.upper()} =====")
    print("\nPredictors (ECE %, Brier, error AUROC, AURC), 15 standard corruptions")
    for severity, row in summary["main"].items():
        cells = [
            f"{name}: {100 * m['ece']:.1f} {m['brier']:.3f} {m['error_auroc']:.3f} {m['aurc']:.3f}"
            for name, m in row["predictors"].items()
            if name != "model2"
        ]
        print(f"{severity}  " + " | ".join(cells))
    for title, group in (("Reverse model order", "main"), ("4 extra corruptions, forward order", "extra")):
        order = "reverse" if group == "main" else "forward"
        print(f"\n{title}: selective risk % at 80% coverage (stage1 single window both)")
        for severity, row in summary[group].items():
            print(f"{severity}  " + "  ".join(f"{100 * m['risk_at_80']:.2f}" for m in row[order].values()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--outputs-dir", default="experiments/corruptions/outputs")
    parser.add_argument("--save-dir", default="docs/results")
    args = parser.parse_args()

    save_dir = Path(args.save_dir)
    targets = {pair: save_dir / f"secondary_pair_{pair}.json" for pair in PAIRS}
    existing = [str(p) for p in targets.values() if p.exists()]
    if existing:
        raise SystemExit(f"STOP: {existing} already exist. Results are never overwritten.")
    summaries = {
        pair: summarize_pair(Path(args.outputs_dir) / folder / "metrics") for pair, folder in PAIRS.items()
    }
    save_dir.mkdir(parents=True, exist_ok=True)
    for pair, summary in summaries.items():
        targets[pair].write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print_tables(pair, summary)
    print(f"\nSaved to {save_dir}")


if __name__ == "__main__":
    main()
