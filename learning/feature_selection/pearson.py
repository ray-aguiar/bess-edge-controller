"""Rank dataset features by their Pearson correlation with each target."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from tools.generate_dataset import dataset_directory, generate_dataset

MODE = "last_step"  # "window" or "last_step"
DATASET_CONFIG = {
    "case": str(ROOT / "data" / "switzerland" / "5bus"),
    "device": "b1",
    "start_date": "2023-01-01",
    "end_date": "2023-12-31",
    "window": 96,
    "block_weeks": 1,
    "extra_features": {"time": ["hour_sin", "hour_cos", "month_sin", "month_cos"], "grid": ["buy_price_01"]},
}


def load_feature_data(config, mode):
    """Load features aggregated by window mean or the final timestep."""
    if mode not in {"window", "last_step"}:
        raise ValueError("mode must be 'window' or 'last_step'")
    dataset_dir = dataset_directory(config)
    if not all((dataset_dir / name).is_file() for name in ("x.pt", "y.pt", "config.json")):
        print(f"Dataset not found at {dataset_dir}; generating it now.")
        generate_dataset(config, dataset_dir)
    else:
        print(f"Using existing dataset: {dataset_dir}")

    metadata = json.loads((dataset_dir / "config.json").read_text(encoding="utf-8"))
    features, targets = metadata["features"], metadata["targets"]
    if metadata["config"].get("features") != features:
        raise ValueError("Dataset feature metadata is inconsistent")
    x = torch.load(dataset_dir / "x.pt", map_location="cpu", weights_only=True)
    y = torch.load(dataset_dir / "y.pt", map_location="cpu", weights_only=True)
    if x.ndim != 3 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError("Expected X [samples, window, features] and Y [samples, targets]")
    if x.shape[-1] != len(features) or y.shape[-1] != len(targets):
        raise ValueError("Dataset tensor dimensions do not match its feature/target metadata")
    if x.shape[0] < 2:
        raise ValueError("At least two samples are required for feature selection")
    names = [".".join(feature) if isinstance(feature, list) else str(feature) for feature in features]
    x = x.mean(dim=1) if mode == "window" else x[:, -1, :]
    return x.numpy(), y.numpy(), names, targets, dataset_dir


def main(config=DATASET_CONFIG, mode=MODE, output_root=ROOT / "results" / "feature_selection"):
    x, y, features, targets, dataset_dir = load_feature_data(config, mode)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / f"pearson_{mode}.csv"
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["feature", *targets])
        for index, name in enumerate(features):
            scores = [float("nan") if np.ptp(x[:, index]) == 0 or np.ptp(y[:, j]) == 0
                      else pearsonr(x[:, index], y[:, j]).statistic for j in range(len(targets))]
            writer.writerow([name, *scores])
    print(f"Saved Pearson correlations to {output_path}")
    return output_path


if __name__ == "__main__":
    main()
