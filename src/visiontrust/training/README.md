# visiontrust.training

Trains a classifier and selects the best checkpoint by **validation** accuracy. The test set never enters this package.

| File | Contents |
|------|----------|
| `metrics.py` | `count_correct`, `EpochAccumulator` (sample-weighted epoch loss/accuracy), `EpochResult` |
| `engine.py` | `train_one_epoch`, `evaluate` (one pass over a DataLoader; cross-entropy loss) |
| `optim.py` | `build_optimizer` (SGD with momentum + weight decay) and `build_scheduler` (cosine, stepped once per epoch, no warm-up), from the `training` config section. Other names raise an error. |
| `checkpoint.py` | `save_checkpoint` / `load_checkpoint` (atomic writes, `weights_only` loading), `resume_config_mismatches` |
| `trainer.py` | `fit`: the epoch loop, `best.pt`/`last.pt`, `metrics.csv`, resume |

## What `fit` writes into the run folder

| File | Contents |
|------|----------|
| `metrics.csv` | One row per epoch: `epoch, train_loss, train_acc, val_loss, val_acc, lr, epoch_time_sec` (accuracies are fractions 0–1; `lr` is the rate used *during* that epoch) |
| `checkpoints/last.pt` | Model, optimizer, scheduler, epoch, best val accuracy/epoch, seed, config, metrics history, RNG states. Rewritten after every epoch. |
| `checkpoints/best.pt` | Same contents, from the epoch with the highest validation accuracy (ties keep the earlier epoch). |

## Resuming

`fit(..., resume=True)` loads `last.pt`, refuses to continue if seed, data split settings, batch size, model or any `training` value differ from the checkpoint, restores the random-number state, and continues with the next epoch. Each epoch's shuffle order depends only on `seed + epoch`, so a resumed run sees the same batch order as an uninterrupted one. Bit-identical results after a resume are verified on CPU with `num_workers=0`. With worker processes or on GPU, random augmentations and some GPU operations are not exactly repeated.

The script that uses this package: `experiments/baseline/train_resnet18.py`.

Not here (on purpose): uncertainty estimation, calibration, cascades, corruption evaluation, test-set evaluation.
