"""Optimize behavior-cloning hyperparameters with persistent Optuna studies."""
import csv
import hashlib
import io
import json
import math
import tempfile
import warnings
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path

import optuna
from optuna.samplers import GPSampler
from tqdm import tqdm

import train
from learning.algorithms.behavior_cloning import Hyperparameter
from tools.generate_dataset import dataset_directory, generate_dataset


ROOT = Path(__file__).resolve().parent

ARCHITECTURE = "lstm"  # "mlp" or "lstm"
N_TRIALS = 5  # Additional trials to run each time this script is executed.

DATASET_CONFIG = deepcopy(train.DATASET_CONFIG)
EVAL_FRACTION = train.EVAL_FRACTION
SEED = train.SEED

PARAMETER_CHOICES = {
    "hidden_size": (32, 64, 128, 256),
    "batch_size": (32, 64, 128, 256),
}
PARAMETER_RANGES = {
    "learning_rate": (1e-5, 1e-2),
    "epochs": (10, 200),
}
EPOCH_STEP = 10
GPSAMPLER_STARTUP_TRIALS = 10
PARAMETER_NAMES = ("hidden_size", "learning_rate", "batch_size", "epochs")


def _validate_settings():
    if ARCHITECTURE not in {"mlp", "lstm"}:
        raise ValueError("ARCHITECTURE must be 'mlp' or 'lstm'")
    if not isinstance(N_TRIALS, int) or isinstance(N_TRIALS, bool) or N_TRIALS < 1:
        raise ValueError("N_TRIALS must be a positive integer")
    if not 0 < EVAL_FRACTION < 1:
        raise ValueError("EVAL_FRACTION must be between 0 and 1")
    if not isinstance(SEED, int) or isinstance(SEED, bool):
        raise ValueError("SEED must be an integer")
    if set(PARAMETER_CHOICES) != {"hidden_size", "batch_size"}:
        raise ValueError("PARAMETER_CHOICES must define hidden_size and batch_size")
    if set(PARAMETER_RANGES) != {"learning_rate", "epochs"}:
        raise ValueError("PARAMETER_RANGES must define learning_rate and epochs")

    for name in ("hidden_size", "batch_size"):
        choices = PARAMETER_CHOICES[name]
        if not choices or len(set(choices)) != len(choices):
            raise ValueError(f"{name} choices must be nonempty and unique")
        if any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            or value & (value - 1)
            for value in choices
        ):
            raise ValueError(f"{name} choices must be positive powers of 2")
    if min(PARAMETER_CHOICES["hidden_size"]) < 2:
        raise ValueError("hidden_size choices must be at least 2")

    for name, bounds in PARAMETER_RANGES.items():
        if len(bounds) != 2:
            raise ValueError(f"{name} range must contain a minimum and maximum")
        low, high = bounds
        if any(
            not isinstance(value, (int, float)) or isinstance(value, bool)
            for value in bounds
        ):
            raise ValueError(f"{name} range bounds must be numeric")
        if low > high:
            raise ValueError(f"{name} range must have minimum <= maximum")
    if PARAMETER_RANGES["learning_rate"][0] <= 0:
        raise ValueError("learning_rate range must be positive")
    epochs = PARAMETER_RANGES["epochs"]
    if any(not isinstance(value, int) for value in epochs) or epochs[0] < EPOCH_STEP:
        raise ValueError(f"epochs bounds must be integers of at least {EPOCH_STEP}")
    if any(value % EPOCH_STEP for value in epochs):
        raise ValueError(f"epochs bounds must be multiples of {EPOCH_STEP}")


def _dataset_path():
    dataset_dir = dataset_directory(DATASET_CONFIG)
    if not all((dataset_dir / name).is_file() for name in ("x.pt", "y.pt", "config.json")):
        print(f"Dataset not found at {dataset_dir}; generating it now.")
        with redirect_stdout(io.StringIO()):
            generate_dataset(DATASET_CONFIG, dataset_dir)
    else:
        print(f"Using existing dataset: {dataset_dir}")
    return dataset_dir


def _objective(dataset_dir):
    def evaluate(trial):
        params = {
            "hidden_size": trial.suggest_categorical(
                "hidden_size", list(PARAMETER_CHOICES["hidden_size"])
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate", *PARAMETER_RANGES["learning_rate"], log=True
            ),
            "batch_size": trial.suggest_categorical(
                "batch_size", list(PARAMETER_CHOICES["batch_size"])
            ),
            "epochs": trial.suggest_int(
                "epochs", *PARAMETER_RANGES["epochs"], step=EPOCH_STEP
            ),
        }
        with tempfile.TemporaryDirectory(prefix=f"bess-hpo-{ARCHITECTURE}-") as temp_dir:
            train.main(
                dataset_dir=dataset_dir,
                architecture=ARCHITECTURE,
                eval_fraction=EVAL_FRACTION,
                hyperparameters=Hyperparameter(**params),
                seed=SEED,
                max_iterations=1,
                output_root=Path(temp_dir),
            )
            report_path = (
                Path(temp_dir)
                / train.TRAINING
                / ARCHITECTURE
                / dataset_dir.name
                / f"seed_{SEED}"
                / "trial_0"
                / "training.json"
            )
            report = json.loads(report_path.read_text(encoding="utf-8"))

        scores = [row["eval_mse"] for row in report["history"]]
        if report["best_epoch"] is None or not scores or any(
            not math.isfinite(score) for score in scores
        ):
            raise ValueError(f"Trial {trial.number} produced invalid validation MSE")
        trial.set_user_attr("best_epoch", report["best_epoch"])
        return min(scores)

    return evaluate


def _is_valid_best_candidate(params):
    sizes_are_powers_of_two = all(
        isinstance(params.get(name), int)
        and not isinstance(params.get(name), bool)
        and params[name] > 0
        and params[name] & (params[name] - 1) == 0
        for name in ("hidden_size", "batch_size")
    )
    epochs = params.get("epochs")
    learning_rate = params.get("learning_rate")
    return (
        sizes_are_powers_of_two
        and isinstance(epochs, int)
        and epochs >= EPOCH_STEP
        and epochs % EPOCH_STEP == 0
        and isinstance(learning_rate, (int, float))
        and math.isfinite(learning_rate)
        and learning_rate > 0
    )


def _save_results(storage, output_dir, context_id):
    summaries = optuna.study.get_all_study_summaries(storage)
    summaries = [
        summary
        for summary in summaries
        if summary.study_name.startswith(f"{ARCHITECTURE}_")
    ]
    studies, rows, candidates = [], [], []

    for summary in summaries:
        study = optuna.load_study(study_name=summary.study_name, storage=storage)
        trials = []
        for trial in study.get_trials(deepcopy=False):
            entry = {
                "number": trial.number,
                "state": trial.state.name,
                "lowest_mse": trial.value,
                "params": trial.params,
                "best_epoch": trial.user_attrs.get("best_epoch"),
                "duration_seconds": (
                    trial.duration.total_seconds() if trial.duration is not None else None
                ),
                "started_at": (
                    trial.datetime_start.isoformat() if trial.datetime_start else None
                ),
                "completed_at": (
                    trial.datetime_complete.isoformat()
                    if trial.datetime_complete
                    else None
                ),
            }
            trials.append(entry)
            rows.append(
                {
                    "study_name": summary.study_name,
                    "context_id": study.user_attrs.get("context_id", ""),
                    "trial_number": trial.number,
                    "state": trial.state.name,
                    **{name: trial.params.get(name, "") for name in PARAMETER_NAMES},
                    "lowest_mse": trial.value if trial.value is not None else "",
                }
            )
            training_context = study.user_attrs.get("training_context")
            if (
                trial.state == optuna.trial.TrialState.COMPLETE
                and study.user_attrs.get("context_id") == context_id
                and _is_valid_best_candidate(trial.params)
            ):
                candidates.append((summary.study_name, trial, training_context))
        studies.append(
            {
                "study_name": summary.study_name,
                "context_id": study.user_attrs.get("context_id"),
                "search_space": study.user_attrs.get("search_space"),
                "training_context": study.user_attrs.get("training_context"),
                "trials": trials,
            }
        )

    with (output_dir / "trials.csv").open("w", newline="", encoding="utf-8") as file:
        columns = [
            "study_name", "context_id", "trial_number", "state",
            *PARAMETER_NAMES, "lowest_mse",
        ]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    best = min(candidates, key=lambda item: item[1].value) if candidates else None
    details = {
        "architecture": ARCHITECTURE,
        "sampler": "GPSampler",
        "studies": studies,
        "best_study": best[0] if best else None,
        "best_trial_number": best[1].number if best else None,
        "best_mse": best[1].value if best else None,
    }
    (output_dir / "trials.json").write_text(
        json.dumps(details, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    if best:
        study_name, trial, training_context = best
        params = trial.params
        assignment = (
            "HYPERPARAMETERS = Hyperparameter("
            f"hidden_size={params['hidden_size']}, "
            f"learning_rate={params['learning_rate']!r}, "
            f"batch_size={params['batch_size']}, epochs={params['epochs']})"
        )
        result = {
            "architecture": ARCHITECTURE,
            "study_name": study_name,
            "trial_number": trial.number,
            "lowest_mse": trial.value,
            "training_context": training_context,
            **{name: params[name] for name in PARAMETER_NAMES},
            "train_py_assignment": assignment,
        }
        (output_dir / "best_hyperparameters.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return best


def run_hpo():
    _validate_settings()
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    search_space = {
        "choices": {name: list(values) for name, values in PARAMETER_CHOICES.items()},
        "ranges": {name: list(bounds) for name, bounds in PARAMETER_RANGES.items()},
        "epoch_step": EPOCH_STEP,
    }
    training_context = json.loads(
        json.dumps(
            {
                "dataset_config": DATASET_CONFIG,
                "eval_fraction": EVAL_FRACTION,
                "seed": SEED,
            },
            sort_keys=True,
            default=str,
        )
    )
    space_id = hashlib.sha256(
        json.dumps(search_space, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:12]
    context_id = hashlib.sha256(
        json.dumps(training_context, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:12]

    output_dir = ROOT / "results" / "optuna" / ARCHITECTURE
    output_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{(output_dir / 'study.db').as_posix()}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        sampler = GPSampler(
            seed=SEED,
            n_startup_trials=GPSAMPLER_STARTUP_TRIALS,
            deterministic_objective=True,
        )
    study = optuna.create_study(
        study_name=f"{ARCHITECTURE}_{space_id}_{context_id}",
        storage=storage,
        direction="minimize",
        sampler=sampler,
        load_if_exists=True,
    )
    if study.user_attrs.get("search_space") not in (None, search_space):
        raise ValueError("Search-space identifier conflict; choose a different range.")
    study.set_user_attr("search_space", search_space)
    study.set_user_attr("training_context", training_context)
    study.set_user_attr("context_id", context_id)

    dataset_dir = _dataset_path()
    with tqdm(
        total=N_TRIALS,
        desc=f"{ARCHITECTURE.upper()} HPO trials",
        position=2,
        unit="trial",
    ) as progress:
        def update_progress(current_study, current_trial):
            progress.update()
            progress.set_postfix(
                study=current_study.study_name, trial=current_trial.number
            )

        study.optimize(
            _objective(dataset_dir),
            n_trials=N_TRIALS,
            callbacks=[update_progress],
            n_jobs=1,
        )

    _save_results(storage, output_dir, context_id)


if __name__ == "__main__":
    run_hpo()
