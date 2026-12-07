"""Train and evaluate the acidaemia (pH ≤ 7.05) model on CTU-UHB FIGO features (Brief 4, M1b).

    python -m ml.train_acidaemia

Protocol (no test-set tuning):
1. `data/splits/ctu_split.csv`: fixed stratified 25 % test hold-out (138 records, 11 acidaemic).
2. On the 414 training records only: repeated stratified 5-fold CV (10 repeats) to pick hyper-parameters for
   logistic regression and XGBoost (mean CV AUC), then the better model family.
3. Out-of-fold (OOF) predictions of the chosen configuration give (a) the decision threshold (Youden J) and
   (b) a logistic recalibration of the scores (class weights distort probabilities).
4. Refit on all training records, predict the test set once. Report AUC + bootstrap CI, sensitivity / specificity at
   the OOF threshold with Wilson CIs, Brier, ECE, reliability; compare with chance (0.5) and with the FIGO
   category alone.
Writes outputs/ctu_metrics.json, outputs/ctu_test_predictions.csv, outputs/ctu_acidaemia_model.json and
docs/paper_figures/ctu_roc.png. Academic research prototype, not a medical device.
"""

from __future__ import annotations

import itertools
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from ml.acidaemia import (  # noqa: E402
    ACIDAEMIA_PH,
    FEATURE_NAMES,
    ROOT,
    SEED,
    SPLIT_PATH,
    auc,
    bootstrap_auc_ci,
    build_dataset,
    calibration,
    make_split,
    sens_spec,
    youden_threshold,
)

OUT = ROOT / "outputs"
FIG = ROOT / "docs" / "paper_figures" / "ctu_roc"
N_REPEATS = 10
LR_GRID = [{"C": c} for c in (0.01, 0.03, 0.1, 0.3, 1.0)]
XGB_GRID = [{"max_depth": d, "n_estimators": n, "min_child_weight": m}
            for d, n, m in itertools.product((2, 3), (100, 300), (1, 5))]


def make_model(family: str, params: dict, pos_weight: float):
    if family == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=params["C"], class_weight="balanced", max_iter=2000))
    import xgboost as xgb

    return xgb.XGBClassifier(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                             scale_pos_weight=pos_weight, random_state=SEED, n_jobs=4, **params)


def oof_scores(family: str, params: dict, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Mean out-of-fold score per record over the CV repeats, and the AUC of every fold."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=N_REPEATS, random_state=SEED)
    acc, cnt, aucs = np.zeros(y.size), np.zeros(y.size), []
    for tr, va in cv.split(X, y):
        m = make_model(family, params, (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))
        m.fit(X[tr], y[tr])
        p = m.predict_proba(X[va])[:, 1]
        acc[va] += p
        cnt[va] += 1
        aucs.append(auc(y[va], p))
    return acc / cnt, aucs


def main() -> None:
    data = build_dataset()
    split = make_split(data["y"])
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(SPLIT_PATH, index=False)
    s = split.set_index("record").loc[data.index]
    train, test = data[s.split == "train"], data[s.split == "test"]
    Xtr, ytr = train[FEATURE_NAMES].to_numpy(float), train["y"].to_numpy()
    Xte, yte = test[FEATURE_NAMES].to_numpy(float), test["y"].to_numpy()

    # ---- model selection on training CV only
    cv_results = []
    for family, grid in (("logreg", LR_GRID), ("xgboost", XGB_GRID)):
        for params in grid:
            oof, aucs = oof_scores(family, params, Xtr, ytr)
            cv_results.append({"family": family, "params": params, "cv_auc_mean": float(np.mean(aucs)),
                               "cv_auc_sd": float(np.std(aucs)), "oof_auc": auc(ytr, oof), "_oof": oof})
            print(f"{family:8s} {params} CV AUC {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
    best = {f: max((r for r in cv_results if r["family"] == f), key=lambda r: r["cv_auc_mean"])
            for f in ("logreg", "xgboost")}
    chosen = max(best.values(), key=lambda r: r["cv_auc_mean"])

    # ---- threshold + recalibration from the chosen model's OOF scores (training data only)
    oof = chosen["_oof"]
    recal = LogisticRegression(C=1e6).fit(np.log(oof / (1 - oof + 1e-12) + 1e-12).reshape(-1, 1), ytr)

    def recalibrate(p: np.ndarray) -> np.ndarray:
        return recal.predict_proba(np.log(p / (1 - p + 1e-12) + 1e-12).reshape(-1, 1))[:, 1]

    thr = youden_threshold(ytr, recalibrate(oof))

    # ---- refit on all training records; touch the test set once
    pos_w = (ytr == 0).sum() / (ytr == 1).sum()
    test_scores, models = {}, {}
    for f, r in best.items():
        m = make_model(f, r["params"], pos_w).fit(Xtr, ytr)
        models[f] = m
        test_scores[f] = m.predict_proba(Xte)[:, 1]
    figo_te = np.nan_to_num(test["figo_category_ordinal"].to_numpy(float), nan=1.0)
    figo_tr = np.nan_to_num(train["figo_category_ordinal"].to_numpy(float), nan=1.0)
    p_final = recalibrate(test_scores[chosen["family"]])

    def summary(y: np.ndarray, p: np.ndarray) -> dict:
        lo, hi = bootstrap_auc_ci(y, p)
        return {"auc": auc(y, p), "auc_ci95": [lo, hi]}

    metrics = {
        "outcome": f"umbilical artery pH <= {ACIDAEMIA_PH} (Chudacek et al. 2014)",
        "n": {"train": int(ytr.size), "train_pos": int(ytr.sum()), "test": int(yte.size), "test_pos": int(yte.sum())},
        "features": FEATURE_NAMES,
        "cv": {"repeats": N_REPEATS, "folds": 5,
               "results": [{k: v for k, v in r.items() if k != "_oof"} for r in cv_results],
               "best_logreg": {k: v for k, v in best["logreg"].items() if k != "_oof"},
               "best_xgboost": {k: v for k, v in best["xgboost"].items() if k != "_oof"},
               "figo_category_only_auc_train": auc(ytr, figo_tr)},
        "chosen": {"family": chosen["family"], "params": chosen["params"],
                   "selected_by": "mean CV AUC on training records",
                   "threshold_recalibrated": thr, "threshold_from": "Youden J on recalibrated OOF predictions"},
        "test": {
            "chosen_model": {**summary(yte, p_final), **sens_spec(yte, p_final, thr), **calibration(yte, p_final)},
            "logreg": summary(yte, test_scores["logreg"]),
            "xgboost": summary(yte, test_scores["xgboost"]),
            "figo_category_only": summary(yte, figo_te),
            "chance_auc": 0.5,
            "prevalence": float(yte.mean()),
        },
        "oof_train_chosen": {"auc": auc(ytr, oof), **sens_spec(ytr, recalibrate(oof), thr)},
    }

    # ---- explanations: standardised LR coefficients and XGBoost mean |SHAP| (training data)
    lr = models["logreg"][-1]
    metrics["explain"] = {"logreg_standardised_coef": dict(zip(FEATURE_NAMES, map(float, lr.coef_[0]), strict=True))}
    import shap

    sv = shap.TreeExplainer(models["xgboost"]).shap_values(Xtr)
    metrics["explain"]["xgboost_mean_abs_shap"] = dict(zip(FEATURE_NAMES, map(float, np.abs(sv).mean(0)),
                                                           strict=True))

    (OUT / "ctu_metrics.json").write_text(json.dumps(metrics, indent=2))
    pd.DataFrame({"record": test.index, "y": yte, "ph": test["ph"], "p_chosen": p_final,
                  "score_logreg": test_scores["logreg"], "score_xgboost": test_scores["xgboost"],
                  "figo_category_ordinal": test["figo_category_ordinal"]}).to_csv(
        OUT / "ctu_test_predictions.csv", index=False)
    save_model(models, chosen, recal, thr)
    plot_roc(yte, {"Chosen model (" + chosen["family"] + ")": p_final, "FIGO category only": figo_te},
             metrics["test"])
    print(json.dumps({"chosen": metrics["chosen"], "test": {k: v for k, v in metrics["test"].items()
                                                             if k != "chosen_model"},
                      "test_chosen": {k: metrics["test"]["chosen_model"][k] for k in
                                      ("auc", "auc_ci95", "sensitivity", "sensitivity_ci", "specificity",
                                       "specificity_ci", "tp", "fn", "tn", "fp", "brier", "ece")}}, indent=2))


def save_model(models: dict, chosen: dict, recal: LogisticRegression, thr: float) -> None:
    meta = {"family": chosen["family"], "params": chosen["params"], "features": FEATURE_NAMES,
            "recalibration": {"coef": float(recal.coef_[0][0]), "intercept": float(recal.intercept_[0])},
            "threshold": thr, "outcome": f"pH <= {ACIDAEMIA_PH}"}
    lr = models["logreg"]
    meta["logreg"] = {"imputer_median": lr[0].statistics_.tolist(), "scaler_mean": lr[1].mean_.tolist(),
                      "scaler_scale": lr[1].scale_.tolist(), "coef": lr[2].coef_[0].tolist(),
                      "intercept": float(lr[2].intercept_[0])}
    if chosen["family"] == "xgboost":
        models["xgboost"].save_model(OUT / "ctu_acidaemia_xgb.json")
        meta["xgboost_model_file"] = "ctu_acidaemia_xgb.json"
    (OUT / "ctu_acidaemia_model.json").write_text(json.dumps(meta, indent=2))


def plot_roc(y: np.ndarray, scores: dict, test_metrics: dict) -> None:
    from sklearn.metrics import roc_curve

    colors = ["#257de0", "#f47230"]   # validated categorical slots 1-2 (dataviz reference palette)
    fig, ax = plt.subplots(figsize=(3.6, 3.6))
    ax.plot([0, 1], [0, 1], color="#999999", lw=1, ls="--", label="Chance (AUC 0.50)")
    for (name, p), c in zip(scores.items(), colors, strict=False):
        fpr, tpr, _ = roc_curve(y, p)
        lo, hi = bootstrap_auc_ci(y, p)
        ax.plot(fpr, tpr, color=c, lw=2,   # straight segments between ROC points (correct for tied scores)
                label=f"{name}: AUC {auc(y, p):.2f} ({lo:.2f}-{hi:.2f})")
    ax.set_xlabel("1 - specificity")
    ax.set_ylabel("Sensitivity")
    ax.set_title(f"CTU-UHB held-out test (n={y.size}, {int(y.sum())} with pH ≤ 7.05)", fontsize=8)
    ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.grid(color="#e6e6e6", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(FIG.with_suffix(".pdf"), bbox_inches="tight")


if __name__ == "__main__":
    main()
