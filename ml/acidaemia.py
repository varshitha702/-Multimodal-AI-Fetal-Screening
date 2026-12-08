"""Neonatal acidaemia from intrapartum CTG features (Brief 4, M1b): dataset, split and metrics.

Outcome: umbilical artery **pH ≤ 7.05**. Chudáček et al., "Open access intrapartum CTG database", BMC Pregnancy
Childbirth 14:16, 2014 (outcome section): "Pathological - pH ≤7.05 [16] is used as a threshold by most studies"
([16] = Amer-Wåhlin & Maršál, Semin Fetal Neonatal Med 16:29-35, 2011). CTU-UHB: 44 of 552 (8.0 %).

Inputs are the FIGO 2015 features of the first stage of labour computed by M1a (`outputs/ctu_features.csv`,
segment "stage1"; the 46 caesarean recordings have no second stage, so their whole recording is first stage).
Only CTG-derived features are used, no clinical variables.

Split: each CTU-UHB recording is a different delivery (no patient appears twice), so a record-level split is a
patient-level split. A fixed, stratified 25 % test set is held out (`data/splits/ctu_split.csv`); model choice and
the decision threshold use out-of-fold predictions of repeated stratified 5-fold CV on the remaining 75 %.

Academic research prototype, not a medical device.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES_CSV = ROOT / "outputs" / "ctu_features.csv"
SPLIT_PATH = ROOT / "data" / "splits" / "ctu_split.csv"
SEED = 42
TEST_FRACTION = 0.25
N_FOLDS = 5

# Chudáček 2014: "Pathological - pH ≤7.05 [16] is used as a threshold by most studies"
ACIDAEMIA_PH = 7.05

# CTG-derived model inputs (event counts are converted to per-hour rates so records of different length compare)
RATE_COLUMNS = ["accelerations", "decelerations", "decel_variable", "decel_late_type", "decel_prolonged",
                "decel_over_5min", "decel_total_area_bpm_min"]
LEVEL_COLUMNS = ["baseline_bpm", "variability_bpm", "reduced_variability_longest_min",
                 "increased_variability_longest_min", "tachycardia_longest_min", "bradycardia_longest_min",
                 "contractions_per_10min", "signal_loss_pct"]
FIGO_ORDINAL = {"normal": 0, "suspicious": 1, "pathological": 2}
FEATURE_NAMES = [f"{c}_per_h" for c in RATE_COLUMNS] + LEVEL_COLUMNS + ["figo_category_ordinal"]


def label(ph: float | np.ndarray) -> np.ndarray:
    """1 if umbilical artery pH ≤ 7.05 (Chudáček 2014), else 0."""
    return (np.asarray(ph, dtype=float) <= ACIDAEMIA_PH).astype(int)


def build_dataset(features_csv: Path = FEATURES_CSV) -> pd.DataFrame:
    """One row per record: stage-1 features (whole record when there is no second stage), y, model inputs."""
    df = pd.read_csv(features_csv)
    stage1 = df[df.segment == "stage1"].set_index("record")
    full = df[df.segment == "full"].set_index("record")
    rows = pd.concat([stage1, full.loc[full.index.difference(stage1.index)]]).sort_index()
    out = pd.DataFrame(index=rows.index)
    out["ph"] = rows["ph"]
    out["y"] = label(rows["ph"])
    out["segment"] = np.where(rows.index.isin(stage1.index), "stage1", "full")
    hours = rows["duration_min"] / 60
    for c in RATE_COLUMNS:
        out[f"{c}_per_h"] = rows[c] / hours
    for c in LEVEL_COLUMNS:
        out[c] = rows[c].astype(float)
    out["figo_category_ordinal"] = rows["figo_category"].map(FIGO_ORDINAL)  # NaN = not assessable
    out.index.name = "record"
    return out


def make_split(y: pd.Series, seed: int = SEED) -> pd.DataFrame:
    """Stratified test hold-out + stratified CV folds on the rest. Deterministic for a given seed."""
    from sklearn.model_selection import StratifiedKFold, train_test_split

    idx = y.index.to_numpy()
    tr, te = train_test_split(idx, test_size=TEST_FRACTION, stratify=y.to_numpy(), random_state=seed)
    split = pd.DataFrame({"record": idx, "split": "train", "fold": -1}).set_index("record")
    split.loc[te, "split"] = "test"
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed)
    ytr = y.loc[tr].to_numpy()
    for k, (_, va) in enumerate(skf.split(tr, ytr)):
        split.loc[tr[va], "fold"] = k
    split["y"] = y
    return split.reset_index().sort_values("record")


# ---------------------------------------------------------------- metrics
def auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return float(roc_auc_score(y, p))


def bootstrap_auc_ci(y: np.ndarray, p: np.ndarray, n: int = 2000, seed: int = SEED) -> tuple[float, float]:
    """Percentile 95 % CI of the AUC, resampling records (stratified, so every resample has both classes)."""
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    vals = []
    for _ in range(n):
        i = np.concatenate([rng.choice(pos, pos.size), rng.choice(neg, neg.size)])
        vals.append(auc(y[i], p[i]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score 95 % interval for a proportion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    den = 1 + z**2 / n
    c = (ph + z**2 / (2 * n)) / den
    h = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2)) / den
    return float(c - h), float(c + h)


def youden_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold maximising sensitivity + specificity - 1 (use on validation / out-of-fold predictions only)."""
    from sklearn.metrics import roc_curve

    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    return float(thr[int(np.argmax(j[1:])) + 1])   # skip the +inf threshold


def sens_spec(y: np.ndarray, p: np.ndarray, thr: float) -> dict:
    y, pred = np.asarray(y), np.asarray(p) >= thr
    tp, fn = int(np.sum(pred & (y == 1))), int(np.sum(~pred & (y == 1)))
    tn, fp = int(np.sum(~pred & (y == 0))), int(np.sum(pred & (y == 0)))
    return {"threshold": thr, "tp": tp, "fn": fn, "tn": tn, "fp": fp,
            "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
            "sensitivity_ci": wilson_ci(tp, tp + fn),
            "specificity": tn / (tn + fp) if tn + fp else float("nan"),
            "specificity_ci": wilson_ci(tn, tn + fp),
            "ppv": tp / (tp + fp) if tp + fp else float("nan"),
            "npv": tn / (tn + fn) if tn + fn else float("nan")}


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 5) -> dict:
    """Brier score, expected calibration error over equal-count bins, and the reliability points."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p)
    groups = np.array_split(order, bins)
    pts = [(float(p[g].mean()), float(y[g].mean()), int(g.size)) for g in groups if g.size]
    ece = sum(n * abs(mp - fy) for mp, fy, n in pts) / y.size
    return {"brier": float(np.mean((p - y) ** 2)), "ece": float(ece),
            "reliability": [{"mean_pred": a, "observed": b, "n": n} for a, b, n in pts]}
