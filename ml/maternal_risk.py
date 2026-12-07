"""UCI Maternal Health Risk dataset (id 863): loading and duplicate inspection (Brief 4, M4).

Ahmed M., Kashem M. A., "Maternal Health Risk", UCI Machine Learning Repository, 2020, doi:10.24432/C5DP5D
(CC BY 4.0). 1,014 rows: Age, SystolicBP, DiastolicBP, BS (blood sugar, mmol/L), BodyTemp (°F), HeartRate (bpm)
→ RiskLevel (low / mid / high risk).

Most rows are exact copies of another row, so any split must keep identical rows together
(see `duplicate_report` and docs/DATASET.md).

Run `python -m ml.maternal_risk` to print the summary used in docs/DATASET.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

CSV_PATH = Path("data/raw/maternal-risk/Maternal Health Risk Data Set.csv")
FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
TARGET = "RiskLevel"
CLASSES = ["low risk", "mid risk", "high risk"]


def load_maternal(path: Path = CSV_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    unknown = set(df[TARGET]) - set(CLASSES)
    if unknown:
        raise ValueError(f"unknown risk levels: {sorted(unknown)}")
    return df


def duplicate_report(df: pd.DataFrame) -> dict:
    """Count exact duplicate rows and feature-identical rows that carry different labels."""
    labels_per_feature_row = df.groupby(FEATURES)[TARGET].nunique()
    unique = df.drop_duplicates()
    return {
        "rows": len(df),
        "unique_rows": len(unique),
        "extra_copies": int(df.duplicated().sum()),
        "rows_in_duplicate_groups": int(df.duplicated(keep=False).sum()),
        "unique_feature_vectors": int(len(labels_per_feature_row)),
        "feature_vectors_with_conflicting_labels": int((labels_per_feature_row > 1).sum()),
        "class_counts_all": {c: int((df[TARGET] == c).sum()) for c in CLASSES},
        "class_counts_unique_rows": {c: int((unique[TARGET] == c).sum()) for c in CLASSES},
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Summarise the UCI Maternal Health Risk dataset")
    ap.add_argument("csv", type=Path, nargs="?", default=CSV_PATH)
    df = load_maternal(ap.parse_args(argv).csv)
    rep = duplicate_report(df)
    rep["ranges"] = {c: [float(df[c].min()), float(df[c].max())] for c in FEATURES}
    rep["heart_rate_below_40"] = int((df["HeartRate"] < 40).sum())
    rep["age_below_15"] = int((df["Age"] < 15).sum())
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
