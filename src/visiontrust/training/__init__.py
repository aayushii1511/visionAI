"""Training of classification models: epochs, optimizer/scheduler, checkpoints, metrics.

No uncertainty estimation or cascade logic lives here; this package only
trains a model and selects the best checkpoint by validation accuracy.
"""

from visiontrust.training.checkpoint import (
    load_checkpoint,
    restore_rng_state,
    resume_config_mismatches,
    save_checkpoint,
)
from visiontrust.training.engine import evaluate, train_one_epoch
from visiontrust.training.metrics import EpochAccumulator, EpochResult, count_correct
from visiontrust.training.optim import build_optimizer, build_scheduler
from visiontrust.training.trainer import CSV_COLUMNS, fit, write_metrics_csv

__all__ = [
    "CSV_COLUMNS",
    "EpochAccumulator",
    "EpochResult",
    "build_optimizer",
    "build_scheduler",
    "count_correct",
    "evaluate",
    "fit",
    "load_checkpoint",
    "restore_rng_state",
    "resume_config_mismatches",
    "save_checkpoint",
    "train_one_epoch",
    "write_metrics_csv",
]
