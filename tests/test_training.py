"""Tests for visiontrust.training and visiontrust.utils.seed/config.

All tests use small synthetic tensors. Most use a tiny linear model so they
run in seconds. One test checks a training step of the real ResNet-18.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from visiontrust.models import build_resnet18
from visiontrust.training import (
    CSV_COLUMNS,
    EpochAccumulator,
    build_optimizer,
    build_scheduler,
    count_correct,
    evaluate,
    fit,
    load_checkpoint,
    resume_config_mismatches,
    save_checkpoint,
    train_one_epoch,
)
from visiontrust.training import trainer as trainer_module
from visiontrust.utils import load_config, set_seed

NUM_CLASSES = 5
CPU = torch.device("cpu")
CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"

TINY_CONFIG = {
    "experiment": {"seed": 0, "deterministic": False},
    "data": {"dataset": "synthetic", "validation_size": 32, "batch_size": 16, "num_workers": 0},
    "model": {"architecture": "tiny"},
    "training": {"epochs": 4, "optimizer": "sgd", "learning_rate": 0.1, "momentum": 0.9,
                 "weight_decay": 5e-4, "lr_scheduler": "cosine"},
    "run": {"max_batches": None, "synthetic": True},
}


# --- helpers ----------------------------------------------------------------


def make_loader(num_samples: int = 64, batch_size: int = 16, data_seed: int = 0, shuffle: bool = False) -> DataLoader:
    g = torch.Generator().manual_seed(data_seed)
    images = torch.randn(num_samples, 3, 8, 8, generator=g)
    labels = torch.randint(0, NUM_CLASSES, (num_samples,), generator=g)
    generator = torch.Generator().manual_seed(data_seed) if shuffle else None
    return DataLoader(TensorDataset(images, labels), batch_size=batch_size, shuffle=shuffle, generator=generator)


def tiny_model(init_seed: int = 0) -> nn.Module:
    torch.manual_seed(init_seed)
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, NUM_CLASSES))


def make_training_objects(init_seed: int = 0, epochs: int = 4):
    model = tiny_model(init_seed)
    optimizer = build_optimizer(model, "sgd", learning_rate=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = build_scheduler(optimizer, "cosine", epochs=epochs)
    return model, optimizer, scheduler


def run_fit(run_dir: Path, init_seed: int = 0, epochs: int = 4, resume: bool = False, config=None):
    model, optimizer, scheduler = make_training_objects(init_seed, epochs)
    history = fit(
        model, make_loader(shuffle=True), make_loader(num_samples=32, data_seed=1), optimizer, scheduler, CPU,
        epochs=epochs, run_dir=run_dir, seed=0, config=config or TINY_CONFIG, resume=resume,
    )
    return model, history


def without_time(history):
    return [{k: v for k, v in row.items() if k != "epoch_time_sec"} for row in history]


def assert_same_weights(a: nn.Module, b: nn.Module) -> None:
    for (name, pa), (_, pb) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(pa, pb), name


# --- metric calculations -------------------------------------------------------


def test_count_correct():
    logits = torch.tensor([[2.0, 1.0], [0.0, 3.0], [5.0, 4.0]])
    targets = torch.tensor([0, 0, 0])
    assert count_correct(logits, targets) == 2  # rows 0 and 2 predict class 0


def test_epoch_accumulator_weights_batches_by_size():
    acc = EpochAccumulator()
    acc.update(1.0, torch.tensor([[1.0, 0.0], [1.0, 0.0]]), torch.tensor([0, 1]))  # 2 samples, 1 correct
    acc.update(4.0, torch.tensor([[0.0, 1.0]]), torch.tensor([1]))  # 1 sample, 1 correct
    result = acc.result()
    assert result.loss == pytest.approx((2 * 1.0 + 1 * 4.0) / 3)  # 2.0, not (1 + 4) / 2
    assert result.accuracy == pytest.approx(2 / 3)
    assert result.num_samples == 3


def test_epoch_accumulator_without_samples_raises():
    with pytest.raises(ValueError):
        EpochAccumulator().result()


# --- one training / validation epoch -------------------------------------------


def test_train_one_epoch_updates_weights_and_reports_metrics():
    model, optimizer, _ = make_training_objects()
    before = [p.detach().clone() for p in model.parameters()]

    result = train_one_epoch(model, make_loader(), nn.CrossEntropyLoss(), optimizer, CPU)

    assert result.num_samples == 64
    assert math.isfinite(result.loss) and result.loss > 0
    assert 0.0 <= result.accuracy <= 1.0
    assert model.training
    assert any(not torch.equal(b, p) for b, p in zip(before, model.parameters()))


def test_evaluate_matches_manual_computation_and_keeps_weights():
    model = tiny_model()
    loader = make_loader(num_samples=70)  # last batch has only 6 samples
    before = [p.detach().clone() for p in model.parameters()]

    result = evaluate(model, loader, nn.CrossEntropyLoss(), CPU)

    images, labels = loader.dataset.tensors
    with torch.no_grad():
        logits = model(images)
    assert result.loss == pytest.approx(nn.functional.cross_entropy(logits, labels).item(), rel=1e-5)
    assert result.accuracy == pytest.approx((logits.argmax(1) == labels).float().mean().item())
    assert result.num_samples == 70
    assert not model.training
    assert all(torch.equal(b, p) for b, p in zip(before, model.parameters()))


def test_max_batches_limits_the_epoch():
    model, optimizer, _ = make_training_objects()
    criterion = nn.CrossEntropyLoss()
    assert train_one_epoch(model, make_loader(), criterion, optimizer, CPU, max_batches=2).num_samples == 32
    assert evaluate(model, make_loader(), criterion, CPU, max_batches=1).num_samples == 16


def test_non_finite_loss_stops_training():
    model, optimizer, _ = make_training_objects()
    with torch.no_grad():
        model[1].weight.fill_(float("nan"))
    with pytest.raises(FloatingPointError):
        train_one_epoch(model, make_loader(), nn.CrossEntropyLoss(), optimizer, CPU)


def test_train_one_epoch_with_resnet18():
    torch.manual_seed(0)
    model = build_resnet18(num_classes=100)
    optimizer = build_optimizer(model, "sgd", learning_rate=0.1, momentum=0.9, weight_decay=5e-4)
    images, labels = torch.randn(8, 3, 32, 32), torch.randint(0, 100, (8,))
    loader = DataLoader(TensorDataset(images, labels), batch_size=4)
    before = model.fc.weight.detach().clone()

    result = train_one_epoch(model, loader, nn.CrossEntropyLoss(), optimizer, CPU)

    assert result.num_samples == 8 and math.isfinite(result.loss)
    assert not torch.equal(before, model.fc.weight)


# --- optimizer and scheduler ---------------------------------------------------------


def test_build_optimizer_uses_config_values():
    train_cfg = load_config(CONFIG_PATH)["training"]
    optimizer = build_optimizer(
        tiny_model(), train_cfg["optimizer"], train_cfg["learning_rate"], train_cfg["momentum"], train_cfg["weight_decay"]
    )
    group = optimizer.param_groups[0]
    assert isinstance(optimizer, torch.optim.SGD)
    assert group["lr"] == train_cfg["learning_rate"]
    assert group["momentum"] == train_cfg["momentum"]
    assert group["weight_decay"] == pytest.approx(float(train_cfg["weight_decay"]))
    assert group["nesterov"] is False


def test_unsupported_optimizer_and_scheduler_are_rejected():
    with pytest.raises(ValueError):
        build_optimizer(tiny_model(), "adam", 0.1, 0.9, 5e-4)
    optimizer = build_optimizer(tiny_model(), "sgd", 0.1, 0.9, 5e-4)
    with pytest.raises(ValueError):
        build_scheduler(optimizer, "step", epochs=10)


def test_cosine_scheduler_follows_formula():
    epochs, lr0 = 10, 0.1
    model = tiny_model()
    optimizer = build_optimizer(model, "sgd", lr0, 0.9, 5e-4)
    scheduler = build_scheduler(optimizer, "cosine", epochs=epochs)
    for e in range(epochs):  # e = number of finished epochs
        expected = lr0 * (1 + math.cos(math.pi * e / epochs)) / 2
        assert optimizer.param_groups[0]["lr"] == pytest.approx(expected)
        optimizer.step()
        scheduler.step()
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-12)


# --- checkpoints ----------------------------------------------------------------


def test_checkpoint_round_trip(tmp_path):
    model, optimizer, scheduler = make_training_objects()
    train_one_epoch(model, make_loader(), nn.CrossEntropyLoss(), optimizer, CPU)  # fills momentum buffers
    scheduler.step()
    path = tmp_path / "ckpt" / "last.pt"
    history = [{"epoch": 1, "train_loss": 1.5, "train_acc": 0.25, "val_loss": 1.6,
                "val_acc": 0.2, "lr": 0.1, "epoch_time_sec": 0.1}]

    save_checkpoint(path, model=model, optimizer=optimizer, scheduler=scheduler, epoch=1,
                    best_val_acc=0.2, best_epoch=1, seed=0, config=TINY_CONFIG, history=history)

    new_model, new_optimizer, new_scheduler = make_training_objects(init_seed=123)
    state = load_checkpoint(path, new_model, new_optimizer, new_scheduler)

    assert_same_weights(model, new_model)
    for p_old, p_new in zip(model.parameters(), new_model.parameters()):
        assert torch.equal(optimizer.state[p_old]["momentum_buffer"], new_optimizer.state[p_new]["momentum_buffer"])
    assert new_scheduler.last_epoch == scheduler.last_epoch == 1
    assert new_optimizer.param_groups[0]["lr"] == pytest.approx(optimizer.param_groups[0]["lr"])
    assert state["epoch"] == 1 and state["best_val_acc"] == 0.2 and state["best_epoch"] == 1
    assert state["seed"] == 0 and state["config"] == TINY_CONFIG and state["history"] == history
    assert not list(tmp_path.rglob("*.tmp"))  # no leftover temporary file


def test_resume_config_mismatches():
    same = {**TINY_CONFIG}
    assert resume_config_mismatches(TINY_CONFIG, same) == []

    machine_specific = {**TINY_CONFIG, "data": {**TINY_CONFIG["data"], "num_workers": 8}, "paths": {"data_dir": "x"}}
    assert resume_config_mismatches(TINY_CONFIG, machine_specific) == []

    changed_lr = {**TINY_CONFIG, "training": {**TINY_CONFIG["training"], "learning_rate": 0.05}}
    mismatches = resume_config_mismatches(TINY_CONFIG, changed_lr)
    assert len(mismatches) == 1 and mismatches[0].startswith("training")


# --- full training loop ------------------------------------------------------------


def test_fit_writes_metrics_csv_and_checkpoints(tmp_path):
    epochs = 3
    _, history = run_fit(tmp_path, epochs=epochs)

    with (tmp_path / "metrics.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0].keys()) == CSV_COLUMNS
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3]
    for row, e in zip(rows, range(epochs)):  # lr column follows the cosine schedule
        assert float(row["lr"]) == pytest.approx(0.1 * (1 + math.cos(math.pi * e / epochs)) / 2)

    last = load_checkpoint(tmp_path / "checkpoints" / "last.pt")
    best = load_checkpoint(tmp_path / "checkpoints" / "best.pt")
    best_row = max(history, key=lambda r: r["val_acc"])  # first epoch with the highest val acc
    assert last["epoch"] == 3
    assert best["epoch"] == best_row["epoch"] == last["best_epoch"]
    assert best["best_val_acc"] == best_row["val_acc"]


def test_fit_is_reproducible(tmp_path):
    model_a, history_a = run_fit(tmp_path / "a")
    model_b, history_b = run_fit(tmp_path / "b")
    assert without_time(history_a) == without_time(history_b)
    assert_same_weights(model_a, model_b)


def test_resume_after_interruption_matches_uninterrupted_run(tmp_path, monkeypatch):
    reference_model, reference_history = run_fit(tmp_path / "uninterrupted")

    # Simulate a crash at the start of epoch 3 (e.g. Colab disconnecting).
    calls = {"n": 0}
    original = trainer_module.train_one_epoch

    def crash_on_third_epoch(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("simulated interruption")
        return original(*args, **kwargs)

    monkeypatch.setattr(trainer_module, "train_one_epoch", crash_on_third_epoch)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        run_fit(tmp_path / "interrupted")
    monkeypatch.setattr(trainer_module, "train_one_epoch", original)
    assert load_checkpoint(tmp_path / "interrupted" / "checkpoints" / "last.pt")["epoch"] == 2

    # Resume with freshly built (differently initialised) objects.
    resumed_model, resumed_history = run_fit(tmp_path / "interrupted", init_seed=999, resume=True)

    assert without_time(resumed_history) == without_time(reference_history)
    assert_same_weights(resumed_model, reference_model)
    with (tmp_path / "interrupted" / "metrics.csv").open(newline="") as f:
        assert [int(r["epoch"]) for r in csv.DictReader(f)] == [1, 2, 3, 4]


def test_resume_refuses_changed_config(tmp_path):
    run_fit(tmp_path, epochs=4)
    changed = {**TINY_CONFIG, "training": {**TINY_CONFIG["training"], "learning_rate": 0.01}}
    with pytest.raises(ValueError, match="learning_rate"):
        run_fit(tmp_path, resume=True, config=changed)


# --- utils: seeding and config ------------------------------------------------------------


@pytest.fixture
def restore_determinism():
    yield
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = False


def test_set_seed_makes_all_generators_reproducible():
    set_seed(7)
    first = (random.random(), np.random.rand(), torch.rand(3))
    set_seed(7)
    second = (random.random(), np.random.rand(), torch.rand(3))
    assert first[0] == second[0] and first[1] == second[1] and torch.equal(first[2], second[2])


def test_set_seed_deterministic_mode(restore_determinism):
    set_seed(0, deterministic=True)
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic and not torch.backends.cudnn.benchmark


def test_load_config_reads_default_yaml():
    cfg = load_config(CONFIG_PATH)
    assert {"experiment", "data", "model", "training"} <= cfg.keys()
