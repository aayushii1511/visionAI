"""Fit the temperature on the calibration split and save it with its metadata.

Run from the project root:

    python experiments/uncertainty/fit_temperature.py \\
        --checkpoint <best.pt> --output-dir <new results folder>

Writes ``calibration_logits.pt`` and ``temperature.json``. Only the calibration
split goes through the model; the official test set is not used.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch

from visiontrust.calibration.temperature import fit_temperature
from visiontrust.evaluation.inference import (
    collect_logits,
    file_sha256,
    load_model_from_checkpoint,
    loaders_from_checkpoint,
)
from visiontrust.uncertainty.msp import max_softmax_probability
from visiontrust.utils import resolve_device, set_seed


def git_commit() -> str:
    """Short commit hash, with ``-dirty`` if tracked files have uncommitted changes."""
    def run(*command: str) -> str:
        return subprocess.run(["git", *command], capture_output=True, text=True, check=True).stdout.strip()

    try:
        commit = run("rev-parse", "--short", "HEAD")
        return f"{commit}-dirty" if run("status", "--porcelain", "--untracked-files=no") else commit
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--data-dir", default="datasets/raw")
    parser.add_argument("--expected-sha256", help="Stop if the checkpoint file has a different checksum.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    result_path = output_dir / "temperature.json"
    if result_path.exists():
        raise SystemExit(f"STOP: {result_path} already exists. Results are never overwritten.")

    checksum = file_sha256(args.checkpoint)
    if args.expected_sha256 and checksum != args.expected_sha256:
        raise SystemExit("STOP: checksum differs from the expected checkpoint.")

    device = resolve_device("auto")
    model, checkpoint = load_model_from_checkpoint(args.checkpoint, device)
    set_seed(checkpoint["config"]["experiment"]["seed"], deterministic=True)
    loaders = loaders_from_checkpoint(checkpoint, args.data_dir, device=device)

    logits, labels = collect_logits(model, loaders.calibration, device)
    fit = fit_temperature(logits, labels)

    confidence_before, prediction = max_softmax_probability(logits)
    confidence_after, _ = max_softmax_probability(logits, fit.temperature)

    record = {
        "experiment_id": "E02-temperature-scaling-resnet18-seed42",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": "calibration",
        "note": "Fitting-split diagnostics only. These are not evaluation results.",
        "temperature": fit.temperature,
        "objective": "mean negative log-likelihood",
        "optimizer": "L-BFGS on log(T), start T=1, max_iter=100, float64",
        "num_samples": fit.num_samples,
        "nll_before": fit.nll_before,
        "nll_after": fit.nll_after,
        "accuracy": (prediction == labels).double().mean().item(),
        "mean_msp_before": confidence_before.mean().item(),
        "mean_msp_after": confidence_after.mean().item(),
        "calib_split_sha256": checkpoint["config"]["run"]["calib_split_sha256"],
        "checkpoint_sha256": checksum,
        "checkpoint_epoch": checkpoint["epoch"],
        "git_commit": git_commit(),
        "torch_version": str(torch.__version__),
        "python_version": platform.python_version(),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"logits": logits, "labels": labels, "indices": list(loaders.calibration.dataset.indices),
         "checkpoint_sha256": checksum},
        output_dir / "calibration_logits.pt",
    )
    result_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
