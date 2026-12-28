"""Draw the report figures from the saved E05 results (both model pairs).

Run from the project root:

    python experiments/figures/make_figures.py

Reads only saved results, so no model is run. PNGs go to ``docs/figures/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, without opening windows
import matplotlib.pyplot as plt
import torch

from visiontrust.data.corruptions import MAIN_CORRUPTIONS
from visiontrust.evaluation.calibration_metrics import calibration_bins, expected_calibration_error
from visiontrust.uncertainty.msp import max_softmax_probability

SEVERITIES = [str(s) for s in range(6)]
METHODS = {
    "stage1_only": ("Model 1 alone", "#777777", "o"),
    "single_threshold": ("Single threshold", "#d55e00", "s"),
    "window": ("Window", "#0072b2", "^"),
    "always_both": ("Both models", "#009e73", "d"),
}


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def finish(figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=200)
    plt.close(figure)
    print("Saved", path)


def line_figure(pairs, value, methods, title, ylabel, path):
    """One panel per model pair; ``value(row, method)`` picks the y value."""
    figure, axes = plt.subplots(1, len(pairs), figsize=(10, 4), sharey=True)
    for axis, (name, folder) in zip(axes, pairs.items()):
        summary = read(folder / "summary.json")
        for method in methods:
            label, colour, marker = METHODS[method]
            axis.plot(range(6), [value(summary[s], method) for s in SEVERITIES],
                      label=label, color=colour, marker=marker)
        axis.set_title(name)
        axis.set_xlabel("Damage strength (0 = clean)")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel(ylabel)
    axes[0].legend()
    figure.suptitle(title)
    finish(figure, path)


def difference_figure(pairs, path):
    settings = {
        "planned": ("Thresholds fixed on clean data", "#d55e00", "s"),
        "same_cost_20": ("Equal model-2 use, 20%", "#0072b2", "^"),
        "same_cost_30": ("Equal model-2 use, 30%", "#56b4e9", "v"),
    }
    figure, axes = plt.subplots(1, len(pairs), figsize=(10, 4.2), sharey=True)
    for axis, (name, folder) in zip(axes, pairs.items()):
        analyses = read(folder / "analysis.json")["analyses"]
        for offset, (setting, (label, colour, marker)) in zip((-0.08, 0, 0.08), settings.items()):
            rows = [analyses[setting][s] for s in SEVERITIES]
            y = [100 * r["difference"] for r in rows]
            errors = [[100 * (r["difference"] - r["ci95_low"]) for r in rows],
                      [100 * (r["ci95_high"] - r["difference"]) for r in rows]]
            axis.errorbar([s + offset for s in range(6)], y, yerr=errors, label=label,
                          color=colour, marker=marker, capsize=3)
        axis.axhline(0, color="black", linewidth=1)
        axis.set_title(name)
        axis.set_xlabel("Damage strength (0 = clean)")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("Window minus single threshold (points)\nbelow 0 = window better")
    axes[0].legend(fontsize=8)
    figure.suptitle("Difference in selective risk at 80% coverage (95% intervals)")
    finish(figure, path)


def reliability_figure(folder: Path, path: Path) -> None:
    """Model 1 of pair A: does its confidence match how often it is right?"""
    temperature = read(folder / "run.json")["temperature_model1"]
    conditions = {"Clean test images": ["clean"],
                  "Strongest damage (15 types)": [f"{c}_5" for c in MAIN_CORRUPTIONS]}
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    for axis, (title, names) in zip(axes, conditions.items()):
        saved = [torch.load(folder / "logits" / f"{n}.pt", weights_only=True) for n in names]
        logits = torch.cat([s["logits1"] for s in saved]).double()
        labels = torch.cat([s["labels"] for s in saved])
        axis.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect")
        for label, t, colour in (("As trained", 1.0, "#d55e00"), (f"Temperature {temperature:.2f}", temperature, "#0072b2")):
            confidence, prediction = max_softmax_probability(logits, t)
            correct = prediction == labels
            bins = [b for b in calibration_bins(confidence, correct) if b.count]
            ece = expected_calibration_error(confidence, correct)
            axis.plot([b.mean_confidence for b in bins], [b.accuracy for b in bins],
                      marker="o", color=colour, label=f"{label} (ECE {100 * ece:.1f}%)")
        axis.set_title(title)
        axis.set_xlabel("Confidence")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    axes[0].set_ylabel("Share actually correct")
    figure.suptitle("Reliability of model 1 (seed 42)")
    finish(figure, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pair-a", default="experiments/corruptions/outputs/E05_test_evaluation")
    parser.add_argument("--pair-b", default="experiments/corruptions/outputs/E05_pair_b")
    parser.add_argument("--output-dir", default="docs/figures")
    args = parser.parse_args()

    pairs = {"Pair A (seeds 42, 43)": Path(args.pair_a), "Pair B (seeds 44, 45)": Path(args.pair_b)}
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)

    line_figure(pairs, lambda row, m: 100 * row[m]["risk_at_80"], list(METHODS),
                "Errors among answered images (80% answered)", "Selective risk (%)",
                output / "risk_vs_severity.png")
    line_figure(pairs, lambda row, m: 100 * row[m]["escalation_rate"], ["single_threshold", "window"],
                "How often model 2 is used when thresholds stay fixed", "Images sent to model 2 (%)",
                output / "model2_use.png")
    difference_figure(pairs, output / "window_minus_single.png")
    reliability_figure(Path(args.pair_a), output / "reliability.png")


if __name__ == "__main__":
    main()
