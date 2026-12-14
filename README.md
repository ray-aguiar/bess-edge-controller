# Local BESS Control

Train and evaluate PyTorch policies that control one BESS using measurements
from its own bus and battery history. A global OPF teacher provides reference
actions; OpenDSS evaluates closed-loop operation.

## Install

Requires Python 3.11+, Git and Git LFS.

```powershell
git lfs install
git clone --recurse-submodules https://github.com/ray-aguiar/bess-edge-controller.git
cd bess-edge-controller
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For an existing checkout, run `git submodule update --init --recursive`.

## Generate data and train

Set the case, dates, window and `extra_features` in [train.py](train.py), then
run:

```powershell
.\.venv\Scripts\python.exe train.py
```

Training reuses matching `x.pt`/`y.pt` tensors when available, otherwise it
generates the teacher dataset first. By default, `train.py` trains both MLP
and LSTM models for each feature configuration in `EXTRA_FEATURES_BLOCKS`.
Edit `ARCHITECTURE` to `"mlp"` or `"lstm"` to run just one architecture, or
edit the architecture and feature lists to choose a smaller batch. Datasets
are saved under `results/datasets/`.

The best validation-MSE model is saved as `best.pt` under `results/train/`.
Its dataset name identifies the selected case, dates, window and features.

## Test

In [test.py](test.py), select the architecture batch, feature configurations,
seed and test dates. Its `ARCHITECTURE` and `EXTRA_FEATURES_BLOCKS` settings
should match those used in [train.py](train.py); the script tests every
configured checkpoint and reports an error if one has not been trained.

```powershell
.\.venv\Scripts\python.exe test.py
```

Results are saved under `results/test/`, including cost/reward, SoC and electrical
CSV measurements. Date ranges include `start_date` and exclude `end_date`.

For comparison baselines, configure `TEST_MODE` at the top of
[test_other.py](test_other.py) as `"no_bess"`, `"rule_based"` or `"opt"`.
For rule-based testing, choose `"voltage_proportional"` or
`"price_moving_average"` with `RULE`. The optimization mode solves the whole
selected interval with perfect foresight, then replays that schedule in
OpenDSS; its cost is an idealized reference, not a real-time control policy.

See [docs/](docs/README.md) for configuration details, formulation and research experiments.
