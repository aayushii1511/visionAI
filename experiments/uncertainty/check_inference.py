"""Check that a checkpoint loads correctly by reproducing its validation accuracy.

Run from the project root:

    python experiments/uncertainty/check_inference.py --checkpoint <path to best.pt>

Only the validation split is evaluated. The calibration split and the official
test set are not run through the model.
"""

from __future__ import annotations

import argparse

from visiontrust.evaluation.inference import (
    collect_logits,
    file_sha256,
    load_model_from_checkpoint,
    loaders_from_checkpoint,
)
from visiontrust.utils import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-dir", default="datasets/raw")
    parser.add_argument("--expected-sha256", help="Stop if the checkpoint file has a different checksum.")
    args = parser.parse_args()

    checksum = file_sha256(args.checkpoint)
    print(f"Checkpoint SHA-256: {checksum}")
    if args.expected_sha256 and checksum != args.expected_sha256:
        raise SystemExit("STOP: checksum differs from the expected checkpoint.")

    device = resolve_device("auto")
    model, checkpoint = load_model_from_checkpoint(args.checkpoint, device)
    loaders = loaders_from_checkpoint(checkpoint, args.data_dir, device=device)
    print("Split fingerprints match the checkpoint.")

    logits, labels = collect_logits(model, loaders.val, device)
    correct = int((logits.argmax(dim=1) == labels).sum())
    accuracy = correct / len(labels)
    recorded = checkpoint["best_val_acc"]

    print(f"Device: {device}")
    print(f"Logits shape: {tuple(logits.shape)}")
    print(f"Validation accuracy now:      {100 * accuracy:.2f}% ({correct}/{len(labels)})")
    print(f"Recorded during training:     {100 * recorded:.2f}%")
    # 0.001 = 5 images out of 5,000: allows tiny numerical differences between machines.
    if abs(accuracy - recorded) > 0.001:
        raise SystemExit("FAIL: accuracy does not match. Do not continue to calibration.")
    print("PASS")


if __name__ == "__main__":
    main()
