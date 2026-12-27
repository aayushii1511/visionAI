"""E05: final evaluation on the clean test set and CIFAR-100-C.

Run from the project root (after run_gating.py):

    python experiments/corruptions/run_test_evaluation.py \\
        --stage1 <seed 42 best.pt> --stage2 <seed 43 best.pt>

Thresholds and temperature come from the calibration split only and stay frozen
(methodology section 9.1). Each condition is saved as soon as it finishes, so a
stopped run continues where it left off when the same command is run again.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from visiontrust.calibration.temperature import fit_temperature
from visiontrust.cascade import apply_gate, fit_gate, summarize
from visiontrust.data.corruptions import (
    EXTRA_CORRUPTIONS,
    MAIN_CORRUPTIONS,
    batches,
    check_labels,
    load_corruption,
)
from visiontrust.evaluation.bootstrap import risk_at_coverage
from visiontrust.evaluation.calibration_metrics import brier_score, expected_calibration_error
from visiontrust.evaluation.inference import (
    collect_logits,
    file_sha256,
    load_model_from_checkpoint,
    loaders_from_checkpoint,
)
from visiontrust.evaluation.selective_metrics import area_under_risk_coverage, error_detection_auroc
from visiontrust.uncertainty.msp import softmax_probabilities
from visiontrust.utils import resolve_device

METHODS = {
    "stage1_only": ("single", 0.0),
    "single_threshold": ("single", 0.2),
    "window": ("window", 0.2),
    "always_both": ("single", 1.0),
}


def score_quality(probs: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    """Accuracy, confidence, calibration and error detection for one predictor."""
    confidence, prediction = probs.max(1)
    correct = prediction == labels
    return {
        "accuracy": correct.double().mean().item(),
        "mean_confidence": confidence.mean().item(),
        "ece": float(expected_calibration_error(confidence, correct)),
        "brier": float(brier_score(probs, labels)),
        "error_auroc": float(error_detection_auroc(confidence, correct)),
        "aurc": float(area_under_risk_coverage(confidence, correct)),
    }


def evaluate_condition(logits1, logits2, labels, gates, temperature: float) -> dict:
    """All metrics for one condition. ``gates[order][method]`` were fitted on calibration."""
    p1, p2 = softmax_probabilities(logits1.double()), softmax_probabilities(logits2.double())
    result = {
        "predictors": {
            "model1": score_quality(p1, labels),
            "model1_temperature_scaled": score_quality(
                softmax_probabilities(logits1.double(), temperature), labels
            ),
            "model2": score_quality(p2, labels),
            "ensemble": score_quality((p1 + p2) / 2, labels),
        }
    }
    for order, pair in (("forward", (p1, p2)), ("reverse", (p2, p1))):
        result[order] = {}
        for name, gate in gates[order].items():
            output = apply_gate(gate, *pair)
            result[order][name] = {
                **summarize(output, labels),
                "risk_at_80": risk_at_coverage(output.confidence, output.prediction == labels, 0.8),
            }
    return result


def write_json(path: Path, content: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def summary_by_severity(metrics_dir: Path) -> dict:
    """Averages over the 15 main corruptions at each severity; severity 0 is clean."""
    summary = {}
    for severity in range(6):
        names = ["clean"] if severity == 0 else [f"{c}_{severity}" for c in MAIN_CORRUPTIONS]
        records = [json.loads((metrics_dir / f"{n}.json").read_text(encoding="utf-8")) for n in names]

        def mean(*keys):
            values = []
            for record in records:
                for key in keys:
                    record = record[key]
                values.append(record)
            return float(np.mean(values))

        summary[str(severity)] = {
            "model1_accuracy": mean("predictors", "model1", "accuracy"),
            "model1_ece": mean("predictors", "model1", "ece"),
            **{
                method: {
                    key: mean("forward", method, key)
                    for key in ("risk_at_80", "coverage", "selective_risk", "escalation_rate")
                }
                for method in METHODS
            },
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage1", required=True)
    parser.add_argument("--stage2", required=True)
    parser.add_argument("--data-dir", default="datasets/raw")
    parser.add_argument("--corrupt-dir", default="datasets/raw/CIFAR-100-C")
    parser.add_argument("--e04-dir", default="experiments/cascade/outputs/E04_gating_validation")
    parser.add_argument("--output-dir", default="experiments/corruptions/outputs/E05_test_evaluation")
    args = parser.parse_args()

    # The models must be the ones that produced the calibration logits.
    e04 = Path(args.e04_dir)
    checksums = [file_sha256(args.stage1), file_sha256(args.stage2)]
    if checksums != json.loads((e04 / "results.json").read_text(encoding="utf-8"))["checkpoint_sha256"]:
        raise SystemExit("STOP: these checkpoints are not the two used in E04, in that order.")
    corrupt_dir = Path(args.corrupt_dir)
    conditions = [("clean", None, 0)] + [
        (f"{c}_{s}", c, s) for c in MAIN_CORRUPTIONS + EXTRA_CORRUPTIONS for s in range(1, 6)
    ]
    missing = [c for c in MAIN_CORRUPTIONS + EXTRA_CORRUPTIONS if not (corrupt_dir / f"{c}.npy").is_file()]
    if missing:
        raise SystemExit(f"STOP: missing corruption files in {corrupt_dir}: {missing}")

    saved = torch.load(e04 / "logits.pt", weights_only=True)
    y_cal = saved["labels"]["calibration"]
    z1, z2 = saved["stage1_calibration"], saved["stage2_calibration"]
    c1, c2 = softmax_probabilities(z1.double()), softmax_probabilities(z2.double())
    temperature = fit_temperature(z1, y_cal).temperature
    gates = {
        order: {n: fit_gate(kind, *pair, escalation=e) for n, (kind, e) in METHODS.items()}
        for order, pair in (("forward", (c1, c2)), ("reverse", (c2, c1)))
    }

    device = resolve_device("auto")
    model1, checkpoint = load_model_from_checkpoint(args.stage1, device)
    model2, _ = load_model_from_checkpoint(args.stage2, device)
    test_set = loaders_from_checkpoint(checkpoint, args.data_dir, num_workers=0, device=device).test.dataset
    labels = torch.tensor(test_set.targets)
    check_labels(corrupt_dir, labels.numpy())

    output_dir = Path(args.output_dir)
    logits_dir, metrics_dir = output_dir / "logits", output_dir / "metrics"
    logits_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(exist_ok=True)

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    run_info = {
        "experiment_id": "E05-test-evaluation",
        "temperature_model1": temperature,
        "gates": {
            order: {n: [g.low, g.high if g.high != float("inf") else "inf", g.tau] for n, g in group.items()}
            for order, group in gates.items()
        },
        "checkpoint_sha256": checksums,
        "git_commit": commit.stdout.strip() or "unknown",
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
        "device": device.type,
    }
    info_path = output_dir / "run.json"
    if info_path.exists():
        previous = json.loads(info_path.read_text(encoding="utf-8"))
        for key in ("checkpoint_sha256", "gates"):
            if previous[key] != run_info[key]:
                raise SystemExit(f"STOP: {key} differs from the earlier part of this run.")
    else:
        run_info["started_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        write_json(info_path, run_info)

    for number, (name, corruption, severity) in enumerate(conditions, start=1):
        metrics_path = metrics_dir / f"{name}.json"
        if metrics_path.exists():
            continue
        started = time.time()
        images = test_set.data if corruption is None else load_corruption(corrupt_dir, corruption, severity)
        logits1, y = collect_logits(model1, batches(images, labels), device)
        logits2, _ = collect_logits(model2, batches(images, labels), device)
        torch.save({"logits1": logits1.clone(), "logits2": logits2.clone(), "labels": y.clone()},
                   logits_dir / f"{name}.pt")
        write_json(metrics_path, evaluate_condition(logits1, logits2, y, gates, temperature))
        print(f"[{number}/{len(conditions)}] {name} done in {time.time() - started:.0f} s", flush=True)

    summary = summary_by_severity(metrics_dir)
    write_json(output_dir / "summary.json", summary)
    print("\nSelective risk at 80% coverage (mean of 15 corruptions; severity 0 = clean)")
    print("severity  accuracy  " + "  ".join(f"{m:>16}" for m in METHODS))
    for severity, row in summary.items():
        print(f"{severity:>8}  {row['model1_accuracy']:8.3f}  "
              + "  ".join(f"{row[m]['risk_at_80']:16.4f}" for m in METHODS))


if __name__ == "__main__":
    main()
