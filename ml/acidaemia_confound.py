"""Confound check for the M1b acidaemia model: how much of the signal is recording quality / delivery mode?

    python -m ml.acidaemia_confound      # -> outputs/ctu_confound.json  (training records only, ~3 min)

Why: in the trained model (ml/train_acidaemia.py) the strongest input is `signal_loss_pct` (largest standardised
logistic coefficient and largest mean |SHAP|). Caesarean recordings have no `Pos. II.st.` marker, so they enter as
the whole recording, which ends with the decision / transfer to theatre (high signal loss), and caesarean babies
are more often acidaemic. Neither is fetal physiology, and delivery mode is not known while the CTG is monitored.

Everything here uses the 414 training records and repeated stratified 5-fold CV (10 repeats) only; the held-out
test set is not touched. Hyper-parameters are fixed to the grid winners of the main run (no re-tuning).
Academic research prototype, not a medical device.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from ml.acidaemia import FEATURE_NAMES, FEATURES_CSV, ROOT, auc, build_dataset, make_split
from ml.train_acidaemia import oof_scores

OUT = ROOT / "outputs" / "ctu_confound.json"
MODELS = {"logreg": {"C": 0.01}, "xgboost": {"max_depth": 3, "n_estimators": 100, "min_child_weight": 5}}
NO_LOSS = [f for f in FEATURE_NAMES if f != "signal_loss_pct"]


def cv(frame: pd.DataFrame, feats: list[str]) -> dict:
    y = frame["y"].to_numpy()
    out = {}
    for fam, p in MODELS.items():
        _, aucs = oof_scores(fam, p, frame[feats].to_numpy(float), y)
        out[fam] = {"cv_auc_mean": float(np.mean(aucs)), "cv_auc_sd": float(np.std(aucs))}
    return out


def main() -> None:
    d = build_dataset()
    meta = pd.read_csv(FEATURES_CSV).drop_duplicates("record").set_index("record")
    d["deliv_type"] = meta.loc[d.index, "deliv_type"]          # CTU-UHB header: 1 vaginal, 2 caesarean
    split = make_split(d["y"]).set_index("record").loc[d.index]
    tr = d[split.split == "train"]
    vag = tr[tr.segment == "stage1"]

    def group(g: pd.DataFrame) -> dict:
        return {"n": len(g), "acidaemic": int(g.y.sum()), "signal_loss_pct_median": float(g.signal_loss_pct.median())}

    res = {
        "note": "training records only, repeated stratified 5-fold CV x10, fixed hyper-parameters",
        "groups": {"vaginal_stage1": group(vag), "caesarean_whole_record": group(tr[tr.segment == "full"]),
                   "train_acidaemic": group(tr[tr.y == 1]), "train_not_acidaemic": group(tr[tr.y == 0])},
        "single_feature_auc": {
            "all_train": {"signal_loss_pct": auc(tr.y, tr.signal_loss_pct),
                          "figo_category_ordinal": auc(tr.y, tr.figo_category_ordinal.fillna(1))},
            "vaginal_stage1": {"signal_loss_pct": auc(vag.y, vag.signal_loss_pct),
                               "figo_category_ordinal": auc(vag.y, vag.figo_category_ordinal.fillna(1))}},
        "cv": {"all_train_all_features": cv(tr, FEATURE_NAMES),
               "all_train_without_signal_loss": cv(tr, NO_LOSS),
               "vaginal_stage1_all_features": cv(vag, FEATURE_NAMES),
               "vaginal_stage1_without_signal_loss": cv(vag, NO_LOSS)},
    }
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
