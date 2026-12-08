"""Maternal risk classifier (low / mid / high) on UCI Maternal Health Risk (Brief 4, M4).

    python -m ml.maternal_model

Writes data/splits/maternal_split.csv, outputs/maternal_metrics.json, outputs/maternal_model.json (+ maternal_xgb.json)
and docs/paper_figures/maternal_shap.png.

Context for the baby's risk, **not a diagnosis**. The labels are the dataset's (Ahmed & Kashem, UCI 863, 2020);
we add no clinical thresholds.

Leakage control: 562 of 1,014 rows are exact copies and 35 feature vectors carry two labels, so the split unit is
the **feature vector** (all copies and both labels of a vector stay in one split). Copies are dropped inside each
split (models train and are scored on unique rows). Split 60 / 20 / 20 of the vectors, stratified by the vector's
most severe label, seed 42.

Model choice on validation only (macro-F1): multinomial logistic regression (C grid) vs XGBoost (small grid).
Calibration: temperature scaling fitted on validation log-loss; expected calibration error (top-label, 10 bins) on
test before and after. Test: macro-F1 with bootstrap 95 % CI, per-class recall with Wilson CI, confusion matrix.
Academic research prototype, not a medical device.
"""

from __future__ import annotations

import itertools
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize_scalar  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from ml.acidaemia import ROOT, wilson_ci  # noqa: E402
from ml.maternal_risk import CLASSES, CSV_PATH, FEATURES, TARGET, load_maternal  # noqa: E402

SEED = 42
SPLIT_PATH = ROOT / "data" / "splits" / "maternal_split.csv"
OUT = ROOT / "outputs"
FIG = ROOT / "docs" / "paper_figures" / "maternal_shap"
LR_GRID = [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)]
XGB_GRID = [{"max_depth": d, "n_estimators": n} for d, n in itertools.product((2, 3, 4), (100, 300))]


# ---------------------------------------------------------------- split
def vector_key(df: pd.DataFrame) -> pd.Series:
    return df[FEATURES].astype(str).agg("|".join, axis=1)


def make_split(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """One row per unique (features, label) row with its split; all rows of a feature vector share the split."""
    u = df.drop_duplicates().reset_index(drop=True)
    u["vector"] = vector_key(u)
    u["y"] = u[TARGET].map({c: i for i, c in enumerate(CLASSES)})
    vec = u.groupby("vector")["y"].max()                     # stratify by the most severe label of the vector
    tr, rest = train_test_split(vec.index.to_numpy(), test_size=0.4, stratify=vec.to_numpy(), random_state=seed)
    va, te = train_test_split(rest, test_size=0.5, stratify=vec.loc[rest].to_numpy(), random_state=seed)
    part = {**{v: "train" for v in tr}, **{v: "val" for v in va}, **{v: "test" for v in te}}
    u["split"] = u["vector"].map(part)
    return u[FEATURES + [TARGET, "split"]]


# ---------------------------------------------------------------- metrics
def ece_top(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def temperature(p_val: np.ndarray, y_val: np.ndarray) -> float:
    logit = np.log(np.clip(p_val, 1e-12, 1))

    def nll(t: float) -> float:
        z = logit / t
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return float(-lp[np.arange(y_val.size), y_val].mean())

    return float(minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x)


def apply_temperature(p: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(p, 1e-12, 1)) / t
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def macro_f1_ci(y: np.ndarray, pred: np.ndarray, n: int = 2000, seed: int = SEED) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = [f1_score(y[i], pred[i], average="macro") for i in (rng.integers(0, y.size, y.size) for _ in range(n))]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------- models
def make_model(family: str, params: dict):
    if family == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=params["C"], max_iter=5000))
    import xgboost as xgb

    return xgb.XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="mlogloss",
                             random_state=SEED, n_jobs=4, **params)


def naive_row_split(df: pd.DataFrame, chosen: dict) -> dict:
    """What a random 80/20 split of all 1,014 rows (copies on both sides) reports for the same model: shows the
    inflation from duplicates. Not used for any decision."""
    y = df[TARGET].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    X = df[FEATURES].to_numpy(float)
    tr, te = train_test_split(np.arange(len(df)), test_size=0.2, stratify=y, random_state=SEED)
    model = make_model(chosen["family"], chosen["params"]).fit(X[tr], y[tr])
    pred = model.predict(X[te])
    seen = set(map(tuple, X[tr]))
    return {"accuracy": float((pred == y[te]).mean()), "macro_f1": float(f1_score(y[te], pred, average="macro")),
            "test_rows_with_identical_features_in_train": int(sum(tuple(r) in seen for r in X[te])),
            "test_rows": int(te.size)}


def top_factors(shap_row: np.ndarray, values: dict, k: int = 3) -> list[dict]:
    """The k features that pushed this prediction most, with direction (for the per-prediction explanation)."""
    order = np.argsort(-np.abs(shap_row))[:k]
    return [{"feature": FEATURES[i], "value": values[FEATURES[i]], "contribution": float(shap_row[i]),
             "direction": "raises" if shap_row[i] > 0 else "lowers"} for i in order]


def main() -> None:
    df = load_maternal(CSV_PATH)
    split = make_split(df)
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(SPLIT_PATH, index=False)
    y_all = split[TARGET].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    X_all = split[FEATURES].to_numpy(float)
    m = {s: (split.split == s).to_numpy() for s in ("train", "val", "test")}
    Xtr, ytr, Xva, yva, Xte, yte = X_all[m["train"]], y_all[m["train"]], X_all[m["val"]], y_all[m["val"]], \
        X_all[m["test"]], y_all[m["test"]]

    results = []
    for family, grid in (("logreg", LR_GRID), ("xgboost", XGB_GRID)):
        for params in grid:
            model = make_model(family, params).fit(Xtr, ytr)
            f1 = f1_score(yva, model.predict(Xva), average="macro")
            results.append({"family": family, "params": params, "val_macro_f1": float(f1), "_m": model})
    best = {f: max((r for r in results if r["family"] == f), key=lambda r: r["val_macro_f1"])
            for f in ("logreg", "xgboost")}
    chosen = max(best.values(), key=lambda r: r["val_macro_f1"])
    t = temperature(chosen["_m"].predict_proba(Xva), yva)

    def test_block(model, temp: float | None) -> dict:
        p = model.predict_proba(Xte)
        pc = apply_temperature(p, temp) if temp else p
        pred = pc.argmax(1)
        cm = confusion_matrix(yte, pred, labels=[0, 1, 2])
        rec = {}
        for i, c in enumerate(CLASSES):
            k, n = int(cm[i, i]), int(cm[i].sum())
            rec[c] = {"recall": k / n, "recall_ci": wilson_ci(k, n), "n": n}
        out = {"macro_f1": float(f1_score(yte, pred, average="macro")), "macro_f1_ci95": macro_f1_ci(yte, pred),
               "accuracy": float((pred == yte).mean()), "per_class": rec, "confusion_matrix": cm.tolist(),
               "ece_uncalibrated": ece_top(yte, p)}
        if temp:
            out["ece_temperature_scaled"] = ece_top(yte, pc)
        return out

    counts = {s: {"unique_rows": int(m[s].sum()), "vectors": int(split[m[s]][FEATURES].drop_duplicates().shape[0]),
                  "classes": {c: int((split[m[s]][TARGET] == c).sum()) for c in CLASSES}} for s in m}
    metrics = {
        "data": {"rows": len(df), "unique_rows": len(split), "split_unit": "feature vector", "splits": counts,
                 "conflicting_vectors_in_test": int(split[m["test"]].groupby(FEATURES)[TARGET].nunique()
                                                    .gt(1).sum())},
        "validation": [{k: v for k, v in r.items() if k != "_m"} for r in results],
        "chosen": {"family": chosen["family"], "params": chosen["params"], "selected_by": "validation macro-F1",
                   "temperature": t},
        "test": {"chosen": test_block(chosen["_m"], t),
                 "logreg": test_block(best["logreg"]["_m"], None),
                 "xgboost": test_block(best["xgboost"]["_m"], None),
                 "majority_class_macro_f1": float(f1_score(yte, np.full(yte.size, np.bincount(ytr).argmax()),
                                                           average="macro"))},
        "naive_row_split_for_comparison": naive_row_split(df, chosen),
    }

    # ---- SHAP on the chosen model (test rows), summary figure and an example explanation
    import shap

    model = chosen["_m"]
    if chosen["family"] == "xgboost":
        sv = np.asarray(shap.TreeExplainer(model).shap_values(Xte))
    else:
        sv = np.asarray(shap.LinearExplainer(model[-1], model[0].transform(Xtr)).shap_values(model[0].transform(Xte)))
    if sv.shape[0] != Xte.shape[0]:                        # (classes, rows, features) -> (rows, features, classes)
        sv = np.moveaxis(sv, 0, -1)
    high = CLASSES.index("high risk")
    metrics["shap_mean_abs_high_risk"] = dict(zip(FEATURES, map(float, np.abs(sv[:, :, high]).mean(0)), strict=True))
    i = int(np.argmax(model.predict_proba(Xte)[:, high]))
    metrics["example_explanation"] = {"row": dict(zip(FEATURES, map(float, Xte[i]), strict=True)),
                                      "predicted": CLASSES[int(model.predict(Xte[i:i + 1])[0])],
                                      "top_factors_high_risk": top_factors(sv[i, :, high],
                                                                           dict(zip(FEATURES, Xte[i], strict=True)))}
    plot_shap(sv[:, :, high], Xte)

    OUT.mkdir(exist_ok=True)
    (OUT / "maternal_metrics.json").write_text(json.dumps(metrics, indent=2))
    save_model(best, chosen, t)
    print(json.dumps({k: metrics[k] for k in ("data", "chosen", "test")}, indent=2))


def plot_shap(sv_high: np.ndarray, X: np.ndarray) -> None:
    """Beeswarm-style summary for the high-risk class: one row per feature, colour = feature value (low -> high)."""
    order = np.argsort(np.abs(sv_high).mean(0))
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    rng = np.random.default_rng(0)
    for r, j in enumerate(order):
        v = X[:, j]
        norm = (v - v.min()) / (np.ptp(v) or 1)
        ax.scatter(sv_high[:, j], r + rng.uniform(-0.25, 0.25, v.size), c=norm, cmap="Blues", vmin=-0.3, vmax=1,
                   s=9, linewidths=0)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_yticks(range(len(order)), [FEATURES[j] for j in order], fontsize=7)
    ax.set_xlabel("SHAP value for 'high risk' (log-odds; right = raises)", fontsize=7)
    ax.set_title("Maternal risk model: feature effects on the held-out test set\n(darker = higher feature value)",
                 fontsize=7.5)
    ax.tick_params(axis="x", labelsize=7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", color="#e6e6e6", lw=0.6)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(FIG.with_suffix(".pdf"), bbox_inches="tight")


def save_model(best: dict, chosen: dict, t: float) -> None:
    lr = best["logreg"]["_m"]
    meta = {"family": chosen["family"], "params": chosen["params"], "features": FEATURES, "classes": CLASSES,
            "temperature": t, "note": "context for the baby's risk, not a diagnosis",
            "logreg": {"scaler_mean": lr[0].mean_.tolist(), "scaler_scale": lr[0].scale_.tolist(),
                       "coef": lr[1].coef_.tolist(), "intercept": lr[1].intercept_.tolist()}}
    if chosen["family"] == "xgboost":
        chosen["_m"].save_model(OUT / "maternal_xgb.json")
        meta["xgboost_model_file"] = "maternal_xgb.json"
    (OUT / "maternal_model.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
