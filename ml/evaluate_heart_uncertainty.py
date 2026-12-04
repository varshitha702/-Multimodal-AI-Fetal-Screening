"""Calibrate (validation) and evaluate (test) the TTA uncertainty of the cardiothoracic ratio.

    python -m ml.evaluate_heart_uncertainty

Same rules as Feature B, fixed before running: thresholds of the "low reliability" flag = 90th percentile of the
CTR SD and of the heart disagreement fraction on the VALIDATION split; the primary CTR is the single pass or the
TTA mean, whichever has the lower validation MAE. On the TEST split: Spearman correlation of the uncertainty with
the actual CTR error (bootstrap 95 % CI) and the error of flagged vs unflagged images.
Writes outputs/heart_uncertainty_calibration.json, outputs/heart_uncertainty_metrics.json and
outputs/heart_uncertainty_predictions.csv.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ml.evaluate_uncertainty import spearman
from ml.focus import FOCUS_DIR, load_split
from ml.heart import HEART_CALIBRATION_PATH, HeartSegmenter, heart_tta, load_gray
from ml.uncertainty import TRANSFORMS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FLAG_PERCENTILE = 90


def main() -> None:
    seg = HeartSegmenter(OUT / "heart_unet_best.pth")
    rows = load_split()
    rows = rows[rows.split.isin(["val", "test"])].reset_index(drop=True)
    recs, t0 = [], time.time()
    for r in rows.itertuples():
        gray = load_gray(FOCUS_DIR / r.image)
        single = seg.predict(gray)
        t = heart_tta(seg, gray)
        recs.append({"image": r.image, "split": r.split, "ref_ctr": r.ctr, "ctr_single": single.ctr,
                     "ctr_tta_mean": t.ctr_mean, "ctr_tta_sd": t.ctr_sd,
                     "disagreement_fraction": t.disagreement_fraction,
                     "passes_without_ratio": sum(v is None for v in t.ctr_passes)})
    df = pd.DataFrame(recs)
    for k in ("single", "tta_mean"):
        df[f"abs_err_{k}"] = (df[f"ctr_{k}"] - df.ref_ctr).abs()
    df.to_csv(OUT / "heart_uncertainty_predictions.csv", index=False, float_format="%.5g")
    val, test = df[df.split == "val"], df[df.split == "test"].dropna(subset=["ctr_tta_sd", "ctr_single"])

    t_sd = float(np.nanpercentile(val.ctr_tta_sd, FLAG_PERCENTILE))
    t_dis = float(np.nanpercentile(val.disagreement_fraction, FLAG_PERCENTILE))
    val_mae = {k: float(val[f"abs_err_{k}"].mean()) for k in ("single", "tta_mean")}
    primary = min(val_mae, key=val_mae.get)
    cal = {"rule": f"thresholds = {FLAG_PERCENTILE}th percentile on the validation split; flag if either is exceeded",
           "thresholds": {"ctr_sd": round(t_sd, 5), "disagreement_fraction": round(t_dis, 4)},
           "primary_ctr": primary, "primary_rule": "lower validation MAE of single pass vs TTA mean",
           "validation_mae": {k: round(v, 5) for k, v in val_mae.items()}, "validation_n": int(len(val)),
           "transforms": [t.name for t in TRANSFORMS]}
    HEART_CALIBRATION_PATH.write_text(json.dumps(cal, indent=2))

    err = test[f"abs_err_{primary}"].to_numpy()
    flagged = ((test.ctr_tta_sd > t_sd) | (test.disagreement_fraction > t_dis)).to_numpy()
    big = err >= np.percentile(err, 90)
    metrics = {
        "split": "held-out FOCUS test (patient-disjoint)", "n": int(len(test)), "n_passes": len(TRANSFORMS),
        "primary_ctr": primary,
        "ctr_mae": {"single": round(float(test.abs_err_single.mean()), 5),
                    "tta_mean": round(float(test.abs_err_tta_mean.mean()), 5)},
        "ctr_sd": {"median": round(float(test.ctr_tta_sd.median()), 5),
                   "p90": round(float(test.ctr_tta_sd.quantile(.9)), 5),
                   "max": round(float(test.ctr_tta_sd.max()), 5)},
        "spearman": {"ctr_sd_vs_abs_error": spearman(test.ctr_tta_sd.to_numpy(), err),
                     "disagreement_vs_abs_error": spearman(test.disagreement_fraction.to_numpy(), err)},
        "flag": {"n_flagged": int(flagged.sum()), "fraction_flagged": round(float(flagged.mean()), 3),
                 "mae_flagged": round(float(err[flagged].mean()), 5) if flagged.any() else None,
                 "mae_unflagged": round(float(err[~flagged].mean()), 5) if (~flagged).any() else None,
                 "largest_10pct_errors_caught": f"{int((flagged & big).sum())}/{int(big.sum())}"},
        "seconds_total": round(time.time() - t0, 1), "device": str(seg.device),
    }
    (OUT / "heart_uncertainty_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(cal, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
