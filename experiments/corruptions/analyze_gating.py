"""E05 analysis: window minus single threshold, per severity, with intervals.

Run from the project root, after ``run_test_evaluation.py``:

    python experiments/corruptions/analyze_gating.py

Two analyses, both at 80% coverage:

- ``planned``: thresholds frozen from calibration (methodology 9.1).
- ``same_cost``: EXPLORATORY, added after seeing the E05 table. In every
  condition the thresholds are reset from that condition's own confidence
  scores (no labels), so both methods send the same share of images to model 2.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from visiontrust.cascade import Gate, apply_gate, fit_gate
from visiontrust.data.corruptions import MAIN_CORRUPTIONS
from visiontrust.evaluation.bootstrap import paired_bootstrap_mean_difference
from visiontrust.uncertainty.msp import softmax_probabilities

NAMES = {"window": "window", "single_threshold": "single"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", default="experiments/corruptions/outputs/E05_test_evaluation")
    parser.add_argument("--resamples", type=int, default=1000)
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_path = results_dir / "analysis.json"
    if output_path.exists():
        raise SystemExit(f"STOP: {output_path} already exists. Results are never overwritten.")
    run = json.loads((results_dir / "run.json").read_text(encoding="utf-8"))
    frozen = {
        method: Gate(kind, *(float(v) for v in run["gates"]["forward"][method]))
        for method, kind in NAMES.items()
    }
    settings = {"planned": None, "same_cost_20": 0.2, "same_cost_30": 0.3}
    record = {"coverage": 0.8, "num_resamples": args.resamples, "seed": 2026, "analyses": {}}

    for severity in range(6):
        conditions = ["clean"] if severity == 0 else [f"{c}_{severity}" for c in MAIN_CORRUPTIONS]
        print(f"Severity {severity}...", flush=True)
        outputs = {s: {m: [] for m in NAMES} for s in settings}
        rates = {s: {m: [] for m in NAMES} for s in settings}
        for condition in conditions:
            saved = torch.load(results_dir / "logits" / f"{condition}.pt", weights_only=True)
            probs = [softmax_probabilities(saved[k].double()) for k in ("logits1", "logits2")]
            for setting, share in settings.items():
                for method, kind in NAMES.items():
                    gate = frozen[method] if share is None else fit_gate(kind, *probs, escalation=share)
                    out = apply_gate(gate, *probs)
                    outputs[setting][method].append((out.confidence, out.prediction == saved["labels"]))
                    rates[setting][method].append(out.escalated.double().mean().item())
        for setting in settings:
            stacked = {
                m: tuple(torch.stack(column) for column in zip(*outputs[setting][m])) for m in NAMES
            }
            result = paired_bootstrap_mean_difference(
                stacked["window"], stacked["single_threshold"], num_resamples=args.resamples
            )
            result["escalation"] = {m: sum(r) / len(r) for m, r in rates[setting].items()}
            record["analyses"].setdefault(setting, {})[str(severity)] = result

    output_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("\nWindow minus single threshold, in points (negative = window makes fewer errors)")
    for setting, rows in record["analyses"].items():
        print(f"\n{setting}\nseverity  difference      95% interval     model-2 use: window / single")
        for severity, r in rows.items():
            print(f"{severity:>8}  {100 * r['difference']:+10.2f}  [{100 * r['ci95_low']:+.2f}, {100 * r['ci95_high']:+.2f}]"
                  f"     {r['escalation']['window']:.0%} / {r['escalation']['single_threshold']:.0%}")


if __name__ == "__main__":
    main()
