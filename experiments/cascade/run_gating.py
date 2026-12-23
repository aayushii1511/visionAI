"""E04: compare the gates. Fit on the calibration split, report on validation.

Run from the project root:

    python experiments/cascade/run_gating.py \\
        --stage1 <seed 42 best.pt> --stage2 <seed 43 best.pt>

This is a development preview: the validation split also chose each model's best
epoch. The official test set is not used.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

from visiontrust.cascade import apply_gate, fit_gate, summarize
from visiontrust.evaluation.inference import (
    collect_logits,
    file_sha256,
    load_model_from_checkpoint,
    loaders_from_checkpoint,
)
from visiontrust.uncertainty.msp import softmax_probabilities
from visiontrust.utils import resolve_device

METHODS = {
    "stage1_only": ("single", 0.0),
    "single_threshold": ("single", 0.2),
    "window": ("window", 0.2),
    "always_both": ("single", 1.0),
}


def evaluate_gates(calibration, validation, labels, coverage: float = 0.8) -> dict:
    """Fit each method on ``calibration`` = (probs1, probs2), report on ``validation``."""
    results = {}
    for name, (kind, escalation) in METHODS.items():
        gate = fit_gate(kind, *calibration, coverage=coverage, escalation=escalation)
        output = apply_gate(gate, *validation)
        results[name] = {
            "low": gate.low,
            "high": gate.high if gate.high != float("inf") else "inf",
            "tau": gate.tau,
            **summarize(output, labels),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage1", required=True)
    parser.add_argument("--stage2", required=True)
    parser.add_argument("--data-dir", default="datasets/raw")
    parser.add_argument("--output-dir", default="experiments/cascade/outputs/E04_gating_validation")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    if (output_dir / "results.json").exists():
        raise SystemExit(f"STOP: {output_dir} already has results. Results are never overwritten.")

    log = Path("research/research_log.md").read_text(encoding="utf-8")
    checksums = [file_sha256(args.stage1), file_sha256(args.stage2)]
    if checksums[0] == checksums[1]:
        raise SystemExit("STOP: stage 1 and stage 2 are the same file.")
    for path, checksum in zip((args.stage1, args.stage2), checksums):
        if checksum not in log:
            raise SystemExit(f"STOP: {path} does not match any checkpoint recorded in the research log.")

    device = resolve_device("auto")
    probs, labels, logits = [], {}, {}
    for stage, path in enumerate((args.stage1, args.stage2), start=1):
        model, checkpoint = load_model_from_checkpoint(path, device)
        loaders = loaders_from_checkpoint(checkpoint, args.data_dir, device=device)
        stage_probs = {}
        for split, loader in (("calibration", loaders.calibration), ("validation", loaders.val)):
            print(f"Running model {stage} on the {split} images...", flush=True)
            z, y = collect_logits(model, loader, device)
            # Both models must have seen exactly the same images in the same order.
            if split in labels and not torch.equal(labels[split], y):
                raise SystemExit(f"STOP: the two models got different {split} images.")
            labels[split] = y
            logits[f"stage{stage}_{split}"] = z
            stage_probs[split] = softmax_probabilities(z.double())
        probs.append(stage_probs)

    calibration = (probs[0]["calibration"], probs[1]["calibration"])
    validation = (probs[0]["validation"], probs[1]["validation"])
    y = labels["validation"]
    both = (validation[0] + validation[1]) / 2
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)

    record = {
        "experiment_id": "E04-gating-validation",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "thresholds_fitted_on": "calibration",
        "results_reported_on": "validation",
        "note": "Development preview, not a final test result.",
        "full_coverage_accuracy": {
            "model1": (validation[0].argmax(1) == y).double().mean().item(),
            "model2": (validation[1].argmax(1) == y).double().mean().item(),
            "both_averaged": (both.argmax(1) == y).double().mean().item(),
        },
        "methods": evaluate_gates(calibration, validation, y),
        "checkpoint_sha256": checksums,
        "git_commit": commit.stdout.strip() or "unknown",
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
        "device": device.type,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save({**logits, "labels": labels}, output_dir / "logits.pt")
    (output_dir / "results.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
