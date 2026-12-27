"""Could the E04 differences be luck? Matched 80% coverage, paired bootstrap.

Run from the project root, after ``run_gating.py``:

    python experiments/cascade/bootstrap_gating.py

Uses only the saved logits, so no model is run. Calibration-split gates are
rebuilt as in E04; each method then answers its most confident 80% of the
validation images. Uncertainty from choosing thresholds and from training the
models is not included in the intervals.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from visiontrust.cascade import apply_gate, fit_gate
from visiontrust.evaluation.bootstrap import paired_bootstrap_difference, risk_at_coverage
from visiontrust.uncertainty.msp import softmax_probabilities

METHODS = {
    "stage1_only": ("single", 0.0),
    "single_threshold": ("single", 0.2),
    "window": ("window", 0.2),
    "always_both": ("single", 1.0),
}
COMPARISONS = [
    ("window", "single_threshold"),
    ("window", "always_both"),
    ("single_threshold", "stage1_only"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results-dir", default="experiments/cascade/outputs/E04_gating_validation")
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output_path = results_dir / "bootstrap.json"
    if output_path.exists():
        raise SystemExit(f"STOP: {output_path} already exists. Results are never overwritten.")

    saved = torch.load(results_dir / "logits.pt", weights_only=True)
    probs = {key: softmax_probabilities(saved[key].double()) for key in saved if key != "labels"}
    calibration = (probs["stage1_calibration"], probs["stage2_calibration"])
    validation = (probs["stage1_validation"], probs["stage2_validation"])
    labels = saved["labels"]["validation"]

    methods = {}
    for name, (kind, escalation) in METHODS.items():
        output = apply_gate(fit_gate(kind, *calibration, escalation=escalation), *validation)
        methods[name] = (output.confidence, output.prediction == labels)

    record = {
        "experiment_id": "E04-bootstrap",
        "coverage": 0.8,
        "num_resamples": 10_000,
        "seed": 2026,
        "risk_at_matched_coverage": {n: risk_at_coverage(*m, 0.8) for n, m in methods.items()},
        "differences": {
            f"{a} - {b}": paired_bootstrap_difference(methods[a], methods[b]) for a, b in COMPARISONS
        },
    }
    output_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
