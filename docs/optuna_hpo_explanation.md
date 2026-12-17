# Optuna behavior-cloning hyperparameter search

## Purpose

`optuna_hpo.py` searches for hyperparameters that produce the lowest
validation mean squared error (MSE) for the behavior-cloning policy. It uses
the dataset-generation helper, network classes, and training procedure from
the project. The HPO script has its own dataset, evaluation-split, and seed
settings, initialized from `train.py` so the defaults remain the same.

Install the project dependencies from `requirements.txt` before running it.

## Settings to edit

At the top of `optuna_hpo.py`, edit:

- `ARCHITECTURE`: choose `"mlp"` or `"lstm"`. Each architecture has separate
  results.
- `N_TRIALS`: number of additional configurations to evaluate each time the
  script runs. A rerun resumes the study for the selected search configuration.
- `DATASET_CONFIG`: dataset case, device, dates, window, block size, and
  optional features. It starts as a deep copy of `train.py`'s configuration,
  so edits here do not change `train.py`.
- `EVAL_FRACTION`: fraction of samples held out for validation. Defaults to
  `train.py`'s value and must be strictly between 0 and 1.
- `SEED`: seed for the split and training randomness. Defaults to `train.py`'s
  value.
- `PARAMETER_CHOICES`: allowed `hidden_size` and `batch_size` values. They must
  be powers of two. Optuna selects only from this list, so it will not suggest
  values such as 233.
- `PARAMETER_RANGES`: minimum and maximum values for `learning_rate` and
  `epochs`. Learning rate is sampled logarithmically. Epochs use a step of 10,
  so `(10, 200)` permits 10, 20, 30, ... 200, but not 33 or 45.

For example:

```python
PARAMETER_CHOICES = {
    "hidden_size": (32, 64, 128, 256),
    "batch_size": (32, 64, 128, 256),
}
PARAMETER_RANGES = {
    "learning_rate": (1e-5, 1e-2),
    "epochs": (10, 200),
}
```

## How a trial is evaluated

1. The script reuses the dataset configured by `DATASET_CONFIG`, generating
   it if it does not exist.
2. Optuna chooses `hidden_size` and `batch_size` from their lists, samples
   `learning_rate` logarithmically, and samples `epochs` in steps of 10.
3. `train.py` trains the selected MLP or LSTM using `EVAL_FRACTION` and `SEED`
   from `optuna_hpo.py`. Keeping these fixed makes trials comparable.
4. `BehaviorCloning` measures validation MSE after every epoch and records the
   epoch with its lowest validation MSE.
5. That lowest validation MSE is the trial's score. Optuna minimizes this
   score; the lowest-scoring eligible completed trial is the best result.

## How Optuna chooses configurations

The script uses Optuna's Gaussian-process sampler (`GPSampler`). For the first
10 trials of each search configuration, it samples independently to collect
observations. It then fits a Gaussian-process model to completed trials and
uses the model to choose promising next configurations. The model balances
exploring less-tested parts of the search space with testing values predicted
to improve validation MSE. This is an informed search, not a guarantee of
finding the global optimum.

## Mixing configurations and resuming

The choices, ranges, dataset configuration, evaluation fraction, and seed are
converted into stable identifiers. A previously used combination resumes its
saved Optuna study and adds `N_TRIALS` new trials. Changing a choice or range
starts a separate search study; changing the dataset, evaluation fraction, or
seed starts a separate training-context study. Prior trials are preserved.
The CSV and JSON exports combine trials from all studies for that architecture,
while the best-hyperparameter file considers only trials matching the current
dataset, evaluation fraction, and seed.

## Output files

For MLP, results are written under `results/optuna/mlp/`; for LSTM, under
`results/optuna/lstm/`.

- `study.db`: persistent Optuna storage. Keep it to resume studies.
- `trials.csv`: one row per trial, with its search configuration,
  training-context ID, hyperparameters, state, and lowest validation MSE.
- `trials.json`: detailed trials grouped by search configuration, including
  choices, ranges, parameters, state, score, duration, and best epoch.
- `best_hyperparameters.json`: best eligible completed trial across the saved
  configurations. Its hyperparameter fields match the `Hyperparameter`
  class. Copy `train_py_assignment` into `train.py`'s `HYPERPARAMETERS` line
  to use it.
