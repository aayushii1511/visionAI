"""E10: gating with temperature-scaled confidence (methodology 9.1, secondary).

Run from the project root (no models are run; only saved logits are read):

    python experiments/corruptions/run_temperature_gating.py

Each model gets its own temperature, fitted on the calibration split, and the
gate thresholds are fitted again on the calibration split with the scaled
probabilities. Window minus single threshold is then computed with and without
scaling. The unscaled numbers must match the earlier E05 analysis, otherwise the
script stops.

Planned before the test results, but run after the unscaled results were seen.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from visiontrust.calibration.temperature import fit_temperature
from visiontrust.cascade import apply_gate, fit_gate, summarize
from visiontrust.data.corruptions import MAIN_CORRUPTIONS
from visiontrust.evaluation.bootstrap import paired_bootstrap_mean_difference
from visiontrust.uncertainty.msp import softmax_probabilities

PAIRS = {
    "a": ("E04_gating_validation", "E05_test_evaluation"),
    "b": ("E04_pair_b", "E05_pair_b"),
}
METHODS = {"window": "window", "single_threshold": "single"}
SETTINGS = {"planned": None, "same_cost_20": 0.2, "same_cost_30": 0.3}
MEASURES = ("coverage", "selective_risk", "escalation_rate")


def evaluate_pair(e04: Path, e05: Path, resamples: int) -> dict:
    """Unscaled and temperature-scaled gating results for one model pair."""
    saved = torch.load(e04 / "logits.pt", weights_only=True)
    labels = saved["labels"]["calibration"]
    calibration = [saved["stage1_calibration"], saved["stage2_calibration"]]
    fitted = [fit_temperature(z, labels).temperature for z in calibration]
    temperatures = {"unscaled": [1.0, 1.0], "scaled": fitted}
    gates = {}
    for version, ts in temperatures.items():
        probs = [softmax_probabilities(z.double(), t) for z, t in zip(calibration, ts)]
        gates[version] = {m: fit_gate(kind, *probs) for m, kind in METHODS.items()}

    record = {"temperatures": fitted, "coverage": 0.8, "num_resamples": resamples, "seed": 2026,
              "unscaled": {}, "scaled": {}}
    for severity in range(6):
        conditions = ["clean"] if severity == 0 else [f"{c}_{severity}" for c in MAIN_CORRUPTIONS]
        print(f"  severity {severity}...", flush=True)
        data = [torch.load(e05 / "logits" / f"{c}.pt", weights_only=True) for c in conditions]
        for version, ts in temperatures.items():
            probs = [
                [softmax_probabilities(d[k].double(), t) for k, t in zip(("logits1", "logits2"), ts)]
                for d in data
            ]
            for setting, share in SETTINGS.items():
                kept = {m: [] for m in METHODS}
                measures = {m: [] for m in METHODS}
                for d, p in zip(data, probs):
                    for method, kind in METHODS.items():
                        gate = gates[version][method] if share is None else fit_gate(kind, *p, escalation=share)
                        out = apply_gate(gate, *p)
                        kept[method].append((out.confidence, out.prediction == d["labels"]))
                        measures[method].append(summarize(out, d["labels"]))
                stacked = {m: tuple(torch.stack(x) for x in zip(*kept[m])) for m in METHODS}
                result = paired_bootstrap_mean_difference(
                    stacked["window"], stacked["single_threshold"], num_resamples=resamples
                )
                for method in METHODS:
                    result[method] = {
                        key: sum(r[key] for r in measures[method]) / len(conditions) for key in MEASURES
                    }
                record[version].setdefault(setting, {})[str(severity)] = result
    return record


def check_against_e05(record: dict, analysis_path: Path) -> None:
    """Stop unless the unscaled differences equal the earlier E05 analysis."""
    earlier = json.loads(analysis_path.read_text(encoding="utf-8"))["analyses"]
    for setting, rows in record["unscaled"].items():
        for severity, row in rows.items():
            old = earlier[setting][severity]["difference"]
            if abs(old - row["difference"]) > 1e-9:
                raise SystemExit(
                    f"STOP: {setting} severity {severity} is {row['difference']:.6f} here "
                    f"but {old:.6f} in {analysis_path}."
                )


def print_table(pair: str, record: dict) -> None:
    t1, t2 = record["temperatures"]
    print(f"\n===== PAIR {pair.upper()} =====  T1={t1:.4f}  T2={t2:.4f}")
    print("Window minus single, points (negative = window makes fewer errors)")
    for setting in SETTINGS:
        print(f"\n{setting}\nseverity  unscaled   scaled      scaled 95% interval    model-2 use w/s   answered w/s")
        for severity, r in record["scaled"][setting].items():
            w, s = r["window"], r["single_threshold"]
            print(f"{severity:>8}  {100 * record['unscaled'][setting][severity]['difference']:+8.2f}"
                  f"  {100 * r['difference']:+7.2f}     [{100 * r['ci95_low']:+.2f}, {100 * r['ci95_high']:+.2f}]"
                  f"      {w['escalation_rate']:.0%} / {s['escalation_rate']:.0%}"
                  f"      {w['coverage']:.0%} / {s['coverage']:.0%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cascade-dir", default="experiments/cascade/outputs")
    parser.add_argument("--corruptions-dir", default="experiments/corruptions/outputs")
    parser.add_argument("--save-dir", default="docs/results")
    parser.add_argument("--resamples", type=int, default=1000)
    args = parser.parse_args()

    for pair, (e04_name, e05_name) in PAIRS.items():
        target = Path(args.save_dir) / f"temperature_pair_{pair}.json"
        if target.exists():
            print(f"{target} already exists, keeping it (results are never overwritten).")
            record = json.loads(target.read_text(encoding="utf-8"))
        else:
            print(f"Pair {pair.upper()}:", flush=True)
            e05 = Path(args.corruptions_dir) / e05_name
            record = evaluate_pair(Path(args.cascade_dir) / e04_name, e05, args.resamples)
            check_against_e05(record, e05 / "analysis.json")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print_table(pair, record)


if __name__ == "__main__":
    main()
