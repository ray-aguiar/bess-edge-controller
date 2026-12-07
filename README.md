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
generates the teacher dataset first. Set `"extra_features": {}` to disable
optional inputs. Datasets are saved under `results/datasets/`, and changing
the architecture lets you train another model from the same data.

The best validation-MSE model is saved as `best.pt` under `results/train/`.
Its dataset name identifies the selected case, dates, window and features.

## Test

In [test.py](test.py), select the model architecture, matching
`MODEL_EXTRA_FEATURES`, seed and test dates. These settings must match the
training configuration recorded with the checkpoint.

```powershell
.\.venv\Scripts\python.exe test.py
```

Results are saved under `results/test/`, including cost/reward, SoC and electrical
CSV measurements. Date ranges include `start_date` and exclude `end_date`.

For comparison baselines, run [test_no_bess.py](test_no_bess.py) to disable
the battery, [test_rule_based.py](test_rule_based.py) to evaluate a rule-based
controller, or [test_opt.py](test_opt.py) for a full-horizon optimization
benchmark. `test_opt.py` optimizes the whole selected interval with perfect
foresight, then replays that schedule in OpenDSS. Its optimization cost is an
idealized reference for comparison with the neural-network and rule-based
controllers, not a real-time control policy.

See [docs/](docs/README.md) for configuration details, formulation and research experiments.
