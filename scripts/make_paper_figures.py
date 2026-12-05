"""Paper-ready, high-resolution colour figures for the IEEE paper and the patent drawings.

    python scripts/make_paper_figures.py

Every figure is drawn from committed result files (outputs/*.csv, outputs/*.json) except the heart segmentation
examples, which run the trained heart checkpoint on three FOCUS test images (needs outputs/heart_unet_best.pth and
data/raw/FOCUS). Writes PNG (300 dpi) and PDF (vector where possible) to docs/paper_figures/.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs"
FIG = ROOT / "docs" / "paper_figures"
SHOTS = ROOT / "docs" / "screenshots"
DPI = 300

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
C = {"heart": "#d62728", "thorax": "#2ca02c", "head": "#1f77b4", "ctg": "#9467bd", "route": "#ff7f0e",
     "fuse": "#17becf", "grey": "#7f7f7f", "warn": "#e6a700"}


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=DPI)
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("wrote", name)


def box(ax, x, y, w, h, text, color, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", linewidth=1.3,
                                edgecolor=color, facecolor=matplotlib.colors.to_rgba(color, 0.12)))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True,
            fontweight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, text="", color="#333333", tx=None, ty=None):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, linewidth=1.2,
                                 color=color))
    if text:
        x = (x1 + x2) / 2 if tx is None else tx
        y = (y1 + y2) / 2 + 0.08 if ty is None else ty
        ax.text(x, y, text, ha="center", va="bottom", fontsize=7, color=color,
                bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none"})


# ------------------------------------------------------------------ 1. system architecture
def architecture() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    box(ax, 0.1, 2.35, 1.6, 0.9, "Ultrasound image\n(any view)", C["grey"], fs=8)
    box(ax, 0.1, 0.25, 1.6, 0.9, "CTG record\n(21 SisPorto\nfeatures)", C["grey"], fs=8)
    box(ax, 2.1, 2.15, 1.9, 1.3, "Routing\nEfficientNet-B0\nplane classifier\n(calibrated)", C["route"], fs=8)
    box(ax, 5.0, 3.85, 2.1, 1.35, "Heart pipeline\n2-channel U-Net (FOCUS)\nheart + thorax ellipses\nCTR, CTAR",
        C["heart"], fs=7.5)
    box(ax, 5.0, 2.15, 2.1, 1.35, "Head pipeline\nTT plane gate\nU-Net (HC18), ellipse\nHC (mm), centile",
        C["head"], fs=7.5)
    box(ax, 5.0, 1.05, 2.1, 0.75, "Re-acquire\n(view not recognised)", C["warn"], fs=7.5)
    box(ax, 5.0, 0.05, 2.1, 0.75, "CTG classifier\nXGBoost + SHAP", C["ctg"], fs=7.5)
    box(ax, 7.4, 2.55, 1.2, 1.7, "Test-time\naugmentation\n(8 passes)\n+/- SD,\nre-scan flag", C["grey"], fs=7)
    box(ax, 8.85, 1.0, 1.55, 3.3, "Fetal health\nsummary\n(rules R1-R9)\n\nHeart\n-> Growth\n-> Image\nquality",
        C["fuse"], fs=8)
    arrow(ax, 1.7, 2.8, 2.1, 2.8)
    arrow(ax, 4.0, 3.2, 5.0, 4.5, "P(thorax) >= 0.924", C["heart"], tx=4.3, ty=4.05)
    arrow(ax, 4.0, 2.8, 5.0, 2.8, "TT plane", C["head"], tx=4.5, ty=2.88)
    arrow(ax, 4.0, 2.35, 5.0, 1.45, "else", C["warn"], tx=4.35, ty=1.75)
    arrow(ax, 1.7, 0.7, 5.0, 0.45)
    arrow(ax, 7.1, 4.5, 7.4, 3.95)
    arrow(ax, 7.1, 2.8, 7.4, 3.0)
    arrow(ax, 8.6, 3.4, 8.85, 3.4)
    arrow(ax, 7.1, 0.45, 8.85, 1.3)
    arrow(ax, 7.1, 1.45, 8.85, 1.8)
    ax.text(5.25, 5.45, "CarmentaAI: heart-first fetal health screening (research prototype, not a medical device)",
            ha="center", fontsize=10, fontweight="bold")
    ax.text(5.25, -0.3, "FastAPI backend (/analyze, /heart/predict, /predict, /ctg/predict, /health-summary) · "
            "Next.js web client", ha="center", fontsize=7.5, color=C["grey"])
    save(fig, "fig01_system_architecture")


# ------------------------------------------------------------------ 2. routing flowchart
def routing_flow() -> None:
    cal = json.loads((OUT / "routing_calibration.json").read_text())
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.set_xlim(0, 7.2)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    box(ax, 2.35, 5.3, 2.5, 0.7, "Ultrasound image", C["grey"])
    box(ax, 2.1, 4.1, 3.0, 0.8, "Plane classifier (temperature-scaled)\nP(plane), P(TT | brain)", C["route"])
    box(ax, 2.1, 2.85, 3.0, 0.8, f"P(brain) x P(TT | brain)\n>= {cal['tt_threshold']:.3f} ?", C["head"])
    box(ax, 2.1, 1.6, 3.0, 0.8, f"P(Fetal thorax) >= {cal['heart_threshold']:.3f} ?", C["heart"])
    box(ax, 5.55, 2.85, 1.55, 0.8, "HEAD\nHC + centile", C["head"], bold=True)
    box(ax, 5.55, 1.6, 1.55, 0.8, "HEART\nCTR +/- SD", C["heart"], bold=True)
    box(ax, 2.35, 0.25, 2.5, 0.8, "RE-ACQUIRE\n(message names the view)", C["warn"], bold=True)
    box(ax, 0.05, 2.2, 1.65, 1.2, "User override\n'analyse as\nheart / head'", C["grey"], fs=7.5)
    arrow(ax, 3.6, 5.3, 3.6, 4.9)
    arrow(ax, 3.6, 4.1, 3.6, 3.65)
    arrow(ax, 5.1, 3.25, 5.55, 3.25, "yes", C["head"])
    arrow(ax, 3.6, 2.85, 3.6, 2.4, "no", tx=3.85, ty=2.5)
    arrow(ax, 5.1, 2.0, 5.55, 2.0, "yes", C["heart"])
    arrow(ax, 3.6, 1.6, 3.6, 1.05, "no", tx=3.85, ty=1.2)
    arrow(ax, 1.7, 2.8, 2.1, 2.8, "", C["grey"])
    ax.text(3.6, 6.12, "Routing rule (thresholds chosen on validation: TT recall >= 95 %, thorax recall >= 95 %)",
            ha="center", fontsize=8.5, fontweight="bold")
    save(fig, "fig02_routing_flowchart")


# ------------------------------------------------------------------ 3. heart segmentation examples
def heart_examples() -> None:
    ckpt = OUT / "heart_unet_best.pth"
    if not ckpt.is_file():
        print("skip heart examples (no checkpoint)")
        return
    from ml.evaluate_heart import overlay
    from ml.focus import FOCUS_DIR
    from ml.heart import HeartSegmenter, load_gray, load_masks

    d = pd.read_csv(OUT / "heart_test_predictions.csv")
    d["err"] = (d.pred_ctr - d.ref_ctr).abs()
    d = d.sort_values("err").reset_index(drop=True)
    picks = [("Best", 0), ("Median", len(d) // 2), ("Worst", len(d) - 1)]
    seg = HeartSegmenter(ckpt)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3))
    for ax, (label, i) in zip(axes, picks, strict=True):
        row = d.iloc[i]
        gray = load_gray(FOCUS_DIR / row.image)
        m = seg.predict(gray)
        ax.imshow(overlay(gray, m.masks, load_masks(row.image).astype(bool), (m.cardiac, m.thorax)))
        ax.set_title(f"{label}: CTR {row.pred_ctr:.3f} vs ref. {row.ref_ctr:.3f}\n"
                     f"Dice heart {row.dice_cardiac:.3f}, thorax {row.dice_thorax:.3f}", fontsize=8.5)
        ax.axis("off")
    fig.suptitle("FOCUS test set: predicted heart (red) and thorax (green) with fitted ellipses; white = reference",
                 fontsize=9.5)
    save(fig, "fig03_heart_segmentation_examples")


# ------------------------------------------------------------------ 4/5. agreement plots
def agreement(pred, ref, xlabel, title, color, name, unit=""):
    diff = pred - ref
    bias, sd = diff.mean(), diff.std(ddof=1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.8))
    lim = [min(pred.min(), ref.min()), max(pred.max(), ref.max())]
    pad = 0.04 * (lim[1] - lim[0])
    lim = [lim[0] - pad, lim[1] + pad]
    a.scatter(ref, pred, s=14, color=color, alpha=0.75, edgecolors="none")
    a.plot(lim, lim, "k--", lw=1)
    a.set_xlim(lim)
    a.set_ylim(lim)
    a.set_xlabel(f"reference {xlabel}")
    a.set_ylabel(f"predicted {xlabel}")
    r = np.corrcoef(pred, ref)[0, 1]
    a.set_title(f"{title} (n = {len(pred)}): r = {r:.3f}, MAE = {np.abs(diff).mean():.3g}{unit}")
    mean = (pred + ref) / 2
    b.scatter(mean, diff, s=14, color=color, alpha=0.75, edgecolors="none")
    for v, ls in ((bias, "-"), (bias - 1.96 * sd, "--"), (bias + 1.96 * sd, "--")):
        b.axhline(v, color="black", ls=ls, lw=1)
        b.text(mean.max(), v, f" {v:+.3g}", va="center", fontsize=7)
    b.set_xlabel(f"mean of predicted and reference {xlabel}")
    b.set_ylabel("predicted − reference")
    b.set_title("Bland–Altman (bias, 95 % limits of agreement)")
    save(fig, name)


def ctr_agreement() -> None:
    d = pd.read_csv(OUT / "heart_test_predictions.csv").dropna(subset=["pred_ctr"])
    agreement(d.pred_ctr.to_numpy(), d.ref_ctr.to_numpy(), "CTR", "CTR agreement, FOCUS test", C["heart"],
              "fig04_ctr_agreement_bland_altman")


def hc_agreement() -> None:
    d = pd.read_csv(OUT / "test_predictions.csv").dropna(subset=["hc_pred_mm"])
    agreement(d.hc_pred_mm.to_numpy(), d.hc_ref_mm.to_numpy(), "HC (mm)", "HC agreement, HC18 test", C["head"],
              "fig05_hc_agreement_bland_altman", " mm")


# ------------------------------------------------------------------ 6/7/9. confusion matrices
def confusion(mat, rows, cols, title, name, cmap="Blues", figsize=(5.2, 4.4), xlabel="predicted", ylabel="true"):
    mat = np.asarray(mat, dtype=float)
    norm = mat / mat.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(rows)):
        for j in range(len(cols)):
            ax.text(j, i, f"{norm[i, j]:.0%}\n({int(mat[i, j])})", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.spines[:].set_visible(False)
    save(fig, name)


def plane_confusion() -> None:
    d = pd.read_csv(OUT / "plane_test_predictions.csv")
    labels = ["Fetal brain", "Fetal abdomen", "Fetal femur", "Fetal thorax", "Maternal cervix", "Other"]
    mat = [[int(((d.plane == t) & (d.pred_plane == p)).sum()) for p in labels] for t in labels]
    acc = (d.plane == d.pred_plane).mean()
    confusion(mat, labels, labels, f"Plane classifier, FETAL_PLANES_DB test (n = {len(d)}, accuracy {acc:.1%})",
              "fig06_plane_confusion", figsize=(6, 5))


def ctg_confusion() -> None:
    d = pd.read_csv(OUT / "ctg_test_predictions.csv")
    labels = ["Normal", "Suspect", "Pathological"]
    mat = [[int(((d["true"] == t) & (d.pred == p)).sum()) for p in labels] for t in labels]
    m = json.loads((OUT / "ctg_metrics.json").read_text())["models"]["xgboost"]["test"]
    confusion(mat, labels, labels, f"CTG XGBoost, UCI test (n = {len(d)}, macro-F1 {m['macro_f1']:.3f})",
              "fig07_ctg_confusion", cmap="Purples", figsize=(4.6, 4))


def routing_confusion() -> None:
    d = pd.read_csv(OUT / "routing_predictions.csv")
    routes = ["heart", "head", "rejected"]
    test = d[(d.source == "FETAL_PLANES_DB") & (d.split == "test")]
    rows, mat = [], []
    for c in ["Fetal thorax", "Fetal brain", "Fetal abdomen", "Fetal femur", "Maternal cervix", "Other"]:
        g = test[test.plane == c]
        rows.append(f"{c} (n={len(g)})")
        mat.append([int((g.route == r).sum()) for r in routes])
    for label, g in (("FOCUS, unseen by router", d[(d.source == "FOCUS") & (d.plane_model_split == "test")]),
                     ("HC18 test split", d[d.source == "HC18"])):
        rows.append(f"{label} (n={len(g)})")
        mat.append([int((g.route == r).sum()) for r in routes])
    confusion(mat, rows, ["heart (CTR)", "head (HC)", "re-acquire"], "Routing of held-out images",
              "fig09_routing_confusion", cmap="Oranges", figsize=(5.8, 5.2), xlabel="route chosen",
              ylabel="image source / true class")


# ------------------------------------------------------------------ 8. SHAP summary
def shap_summary() -> None:
    s = json.loads((OUT / "ctg_metrics.json").read_text())["shap_mean_abs_test"]
    feats = sorted({f for cls in s.values() for f in cls}, key=lambda f: -max(s[c].get(f, 0) for c in s))[:10]
    y = np.arange(len(feats))
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    colors = {"Normal": "#2ca02c", "Suspect": "#e6a700", "Pathological": "#d62728"}
    h = 0.27
    for k, cls in enumerate(["Normal", "Suspect", "Pathological"]):
        ax.barh(y + (k - 1) * h, [s[cls].get(f, 0) for f in feats], height=h, color=colors[cls], label=cls)
    ax.set_yticks(y, feats)
    ax.invert_yaxis()
    ax.set_xlabel("mean |SHAP value| on the test split (log-odds)")
    ax.set_title("CTG: most influential SisPorto features per class (top 8 stored per class)")
    ax.legend(frameon=False)
    save(fig, "fig08_ctg_shap_summary")


# ------------------------------------------------------------------ 10. UI screenshots
def ui() -> None:
    for src, dst in (("ui_heart_result.png", "fig10a_ui_heart_result"),
                     ("ui_health_summary_heart.png", "fig10b_ui_fetal_health_summary"),
                     ("ui_route_reacquire.png", "fig10c_ui_route_reacquire")):
        if (SHOTS / src).is_file():
            shutil.copy(SHOTS / src, FIG / f"{dst}.png")
            print("copied", dst)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    architecture()
    routing_flow()
    heart_examples()
    ctr_agreement()
    hc_agreement()
    plane_confusion()
    ctg_confusion()
    shap_summary()
    routing_confusion()
    ui()


if __name__ == "__main__":
    main()
