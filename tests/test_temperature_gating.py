"""End-to-end check of the temperature-scaled gating script on small fake logits."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest
import torch

from visiontrust.data.corruptions import MAIN_CORRUPTIONS

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "corruptions" / "run_temperature_gating.py"
spec = importlib.util.spec_from_file_location("run_temperature_gating", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fake(generator, n=200, classes=5):
    labels = torch.randint(classes, (n,), generator=generator)
    logits = []
    for _ in range(2):
        z = torch.randn(n, classes, generator=generator)
        z[torch.arange(n), labels] += 1.5
        logits.append(3 * z)  # overconfident on purpose
    return logits, labels


def test_scaled_results_and_check_against_e05(tmp_path):
    generator = torch.Generator().manual_seed(0)
    (z1, z2), y = fake(generator)
    torch.save({"stage1_calibration": z1, "stage2_calibration": z2, "labels": {"calibration": y}},
               tmp_path / "logits.pt")
    (tmp_path / "logits").mkdir()
    names = ["clean"] + [f"{c}_{s}" for c in MAIN_CORRUPTIONS for s in range(1, 6)]
    for name in names:
        (a, b), labels = fake(generator)
        torch.save({"logits1": a, "logits2": b, "labels": labels}, tmp_path / "logits" / f"{name}.pt")

    record = module.evaluate_pair(tmp_path, tmp_path, resamples=20)
    assert all(t > 1 for t in record["temperatures"])
    assert set(record["scaled"]) == set(module.SETTINGS)
    assert record["scaled"]["planned"]["5"]["window"]["coverage"] > 0

    analysis = tmp_path / "analysis.json"
    analysis.write_text(json.dumps({"analyses": record["unscaled"]}))
    module.check_against_e05(record, analysis)
    wrong = {k: {s: {"difference": r["difference"] + 0.01} for s, r in v.items()}
             for k, v in record["unscaled"].items()}
    analysis.write_text(json.dumps({"analyses": wrong}))
    with pytest.raises(SystemExit):
        module.check_against_e05(record, analysis)
