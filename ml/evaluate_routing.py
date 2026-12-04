"""Calibrate (validation) and evaluate (test) the heart / head / re-acquire routing.

    python -m ml.evaluate_routing

* Heart threshold: on the plane model's VALIDATION split of FETAL_PLANES_DB, the highest P(thorax) threshold with
  thorax recall >= 95 % (rule fixed before running, as for the TT gate).
* Test: FETAL_PLANES_DB test split (patient-disjoint from the plane model's training), routed by true class;
  FOCUS images the plane model has NOT seen (plane_model_split == test), and separately those it has seen;
  HC18 images of our HC18 test split.
Writes outputs/routing_calibration.json, outputs/routing_metrics.json, outputs/routing_predictions.csv and
docs/figures/routing_confusion.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ml.focus import FOCUS_DIR, FPDB_DIR  # noqa: E402
from ml.focus import load_split as load_focus  # noqa: E402
from ml.heart import load_gray  # noqa: E402
from ml.planes import PLANES, PlaneClassifier  # noqa: E402
from ml.routing import ROUTING_CALIBRATION_PATH, TARGET_RECALL, THORAX, choose_threshold, route  # noqa: E402
from ml.split import load_split as load_hc18  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = ROOT / "docs" / "figures"
HC18_DIR = ROOT / "data" / "raw" / "HC18" / "training_set"
ROUTES = ["heart", "head", "rejected"]


def classify(clf: PlaneClassifier, paths: list[Path]) -> pd.DataFrame:
    rows = []
    for i, p in enumerate(paths):
        r = clf.check(load_gray(p))
        rows.append({**{f"p_{k}": v for k, v in r.plane_probabilities.items()}, "tt_probability": r.tt_probability,
                     "pred_plane": r.plane})
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{len(paths)}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    clf = PlaneClassifier(OUT / "plane_classifier_best.pth")
    planes = pd.read_csv(ROOT / "data" / "splits" / "fetal_planes_split.csv")
    fp = planes[planes.split.isin(["val", "test"])].reset_index(drop=True)
    print(f"Classifying {len(fp)} FETAL_PLANES_DB val/test images")
    fp = pd.concat([fp, classify(clf, [FPDB_DIR / "Images" / f"{n}.png" for n in fp.image])], axis=1)
    fp["source"] = "FETAL_PLANES_DB"

    focus = load_focus()
    print(f"Classifying {len(focus)} FOCUS images")
    fo = pd.concat([focus[["image", "split", "plane_model_split"]].rename(columns={"split": "focus_split"}),
                    classify(clf, [FOCUS_DIR / r for r in focus.image])], axis=1)
    fo["source"] = "FOCUS"
    hc = load_hc18()
    hc = hc[hc.split == "test"].reset_index(drop=True)
    print(f"Classifying {len(hc)} HC18 test images")
    hcp = pd.concat([hc[["filename"]].rename(columns={"filename": "image"}),
                     classify(clf, [HC18_DIR / n for n in hc.filename])], axis=1)
    hcp["source"] = "HC18"

    # ---- validation: heart threshold ----
    val = fp[fp.split == "val"]
    t_heart = choose_threshold(val[f"p_{THORAX}"].tolist(), (val.plane == THORAX).tolist())
    nonthorax_val = val[val.plane != THORAX]
    cal = {"rule": f"highest P(thorax) threshold with thorax recall >= {TARGET_RECALL:.0%} on the plane model's "
                   "validation split; head first (TT gate), then heart, else re-acquire",
           "heart_threshold": round(t_heart, 4), "tt_threshold": clf.threshold,
           "validation": {"thorax_images": int((val.plane == THORAX).sum()),
                          "thorax_recall": round(float((val[val.plane == THORAX][f"p_{THORAX}"] >= t_heart).mean()), 4),
                          "non_thorax_routed_to_heart": round(
                              float((nonthorax_val[f"p_{THORAX}"] >= t_heart).mean()), 4)}}
    ROUTING_CALIBRATION_PATH.write_text(json.dumps(cal, indent=2))

    def apply(df: pd.DataFrame) -> pd.Series:
        return pd.Series([route({k: r[f"p_{k}"] for k in PLANES}, r["tt_probability"], clf.threshold, t_heart)
                          .analysis_type for r in df.to_dict("records")], index=df.index)

    all_df = pd.concat([fp, fo, hcp], ignore_index=True)
    all_df["route"] = apply(all_df)
    all_df.to_csv(OUT / "routing_predictions.csv", index=False, float_format="%.5g")

    test = all_df[(all_df.source == "FETAL_PLANES_DB") & (all_df.split == "test")]
    by_class = {c: {r: int((g.route == r).sum()) for r in ROUTES} | {"n": int(len(g))}
                for c, g in test.groupby("plane")}
    tt = test[(test.plane == "Fetal brain") & (test.brain_plane.str.strip() == "Trans-thalamic")]
    fo_all = all_df[all_df.source == "FOCUS"]
    fo_unseen = fo_all[fo_all.plane_model_split == "test"]
    fo_seen = fo_all[fo_all.plane_model_split != "test"]
    hc_r = all_df[all_df.source == "HC18"]

    def frac(df, r):
        return {"n": int(len(df)), "fraction": round(float((df.route == r).mean()), 4),
                "routes": {k: int((df.route == k).sum()) for k in ROUTES}}

    metrics = {
        "heart_threshold": round(t_heart, 4), "tt_threshold": clf.threshold,
        "fetal_planes_db_test_by_true_class": by_class,
        "thorax_test_routed_to_heart": frac(test[test.plane == THORAX], "heart"),
        "non_thorax_test_routed_to_heart": frac(test[test.plane != THORAX], "heart"),
        "trans_thalamic_test_routed_to_head": frac(tt, "head"),
        "focus_unseen_by_plane_model_routed_to_heart": frac(fo_unseen, "heart"),
        "focus_seen_by_plane_model_routed_to_heart": frac(fo_seen, "heart"),
        "focus_test_split_routed_to_heart": frac(fo_all[fo_all.focus_split == "test"], "heart"),
        "hc18_test_routes": frac(hc_r, "head"),
        "focus_unseen_p_thorax": {"median": round(float(fo_unseen[f"p_{THORAX}"].median()), 4),
                                  "min": round(float(fo_unseen[f"p_{THORAX}"].min()), 4)},
    }
    (OUT / "routing_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(cal, indent=2))
    print(json.dumps(metrics, indent=2))

    # confusion figure: true class (FPDB test, plus FOCUS-unseen and HC18 rows) x route
    rows = [*PLANES, "FOCUS (unseen)", "HC18 test"]
    mat = np.array([[by_class[c][r] for r in ROUTES] for c in PLANES]
                   + [[metrics["focus_unseen_by_plane_model_routed_to_heart"]["routes"][r] for r in ROUTES],
                      [metrics["hc18_test_routes"]["routes"][r] for r in ROUTES]], dtype=float)
    norm = mat / mat.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 6.0))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(rows)):
        for j in range(len(ROUTES)):
            ax.text(j, i, f"{norm[i, j]:.0%}\n({int(mat[i, j])})", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(ROUTES)), ["heart\n(CTR)", "head\n(HC)", "re-acquire"])
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel("route chosen")
    ax.set_title(f"Routing on held-out images (heart threshold {t_heart:.3f})", fontsize=10)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "routing_confusion.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
