"""Rank dataset features by mutual information with each target."""
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from sklearn.feature_selection import mutual_info_regression

from learning.feature_selection.pearson import load_feature_data

MODE = "last_step"  # "window" or "last_step"
DATASET_CONFIG = {
    "case": str(ROOT / "data" / "switzerland" / "5bus"),
    "device": "b1",
    "start_date": "2023-01-01",
    "end_date": "2023-12-31",
    "window": 96,
    "block_weeks": 1,
    "extra_features": {"time": ["hour_sin", "hour_cos", "month_sin", "month_cos"], "grid": ["buy_price_01"]}
}


def main(config=DATASET_CONFIG, mode=MODE, output_root=ROOT / "results" / "feature_selection"):
    x, y, features, targets, dataset_dir = load_feature_data(config, mode)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    output_path = output_root / f"mutual_information_{mode}.csv"
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["feature", *targets])
        scores = [mutual_info_regression(x, y[:, j], random_state=0) for j in range(len(targets))]
        for index, name in enumerate(features):
            writer.writerow([name, *(float(target_scores[index]) for target_scores in scores)])
    print(f"Saved mutual information scores to {output_path}")
    return output_path


if __name__ == "__main__":
    main()
