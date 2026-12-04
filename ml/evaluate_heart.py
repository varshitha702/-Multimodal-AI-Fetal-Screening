"""Evaluate the heart/thorax U-Net and the cardiothoracic ratio on the held-out FOCUS test split.

    python -m ml.evaluate_heart [--checkpoint outputs/heart_unet_best.pth] [--split test]

Metrics (all at original image resolution, against the FOCUS reference annotations):
* per structure: Dice and IoU of the predicted region; Dice of the fitted ellipse vs the reference ellipse (what
  the official FOCUS toolkit scores); HD95 in pixels;
* CTR (minor-axis diameter ratio) and CTAR (area ratio): MAE with bootstrap 95 % CI, bias, Bland-Altman limits,
  Pearson r, and the FOCUS paper metric P_CTR = 1 - |R_true - R_pred| / R_true, against both our reference
  definition and the official-toolkit value (``ctr_official``).
Writes outputs/heart_{split}_metrics.json, outputs/heart_{split}_predictions.csv and, for the test split,
docs/figures/heart_examples.png and docs/figures/heart_ctr_agreement.png.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage  # noqa: E402

from ml.focus import FOCUS_DIR, ctr_precision, load_split  # noqa: E402
from ml.heart import CHANNELS, HeartSegmenter, load_gray, load_masks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = ROOT / "docs" / "figures"
COLORS = {"cardiac": (230, 60, 60), "thorax": (60, 200, 90)}  # RGB


def dice(a: np.ndarray, b: np.ndarray) -> float:
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float("nan")


def hd95(a: np.ndarray, b: np.ndarray) -> float:
    """95th-percentile symmetric Hausdorff distance between the region boundaries, in pixels."""
    if not a.any() or not b.any():
        return float("nan")
    ea = a ^ ndimage.binary_erosion(a)
    eb = b ^ ndimage.binary_erosion(b)
    da = ndimage.distance_transform_edt(~eb)[ea]
    db = ndimage.distance_transform_edt(~ea)[eb]
    return float(np.percentile(np.concatenate([da, db]), 95))


def ellipse_mask(shape, x, y, a, b, theta) -> np.ndarray:
    """Filled ellipse drawn exactly as the official FOCUS toolkit draws it."""
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (int(x + .5), int(y + .5)), (int(a + .5), int(b + .5)), int(theta + .5), 0, 360, 1, -1)
    return m.astype(bool)


def bootstrap_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]


def agreement(pred: np.ndarray, ref: np.ndarray) -> dict:
    diff = pred - ref
    sd = diff.std(ddof=1)
    return {"mae": round(float(np.abs(diff).mean()), 4), "mae_ci95": bootstrap_ci(np.abs(diff)),
            "bias": round(float(diff.mean()), 4), "sd_diff": round(float(sd), 4),
            "loa_low": round(float(diff.mean() - 1.96 * sd), 4), "loa_high": round(float(diff.mean() + 1.96 * sd), 4),
            "pearson_r": round(float(np.corrcoef(pred, ref)[0, 1]), 4),
            "mape_percent": round(float((np.abs(diff) / ref).mean() * 100), 2)}


def overlay(gray: np.ndarray, masks: np.ndarray, ref: np.ndarray | None, fits) -> np.ndarray:
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    for c, name in enumerate(CHANNELS):
        col = COLORS[name]
        if ref is not None:
            cs, _ = cv2.findContours(ref[c].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(rgb, cs, -1, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        fill = rgb.copy()
        fill[masks[c] > 0] = col
        rgb = cv2.addWeighted(rgb, 0.78, fill, 0.22, 0)
        f = fits[c]
        if f is not None:
            cv2.ellipse(rgb, ((f.cx, f.cy), (2 * f.semi_major, 2 * f.semi_minor), f.angle_deg), col, 2, cv2.LINE_AA)
    return rgb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(OUT / "heart_unet_best.pth"))
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    seg = HeartSegmenter(args.checkpoint)
    rows = load_split()
    rows = rows[rows.split == args.split].reset_index(drop=True)
    recs, keep_for_fig = [], {}
    t0 = time.time()
    for r in rows.itertuples():
        gray = load_gray(FOCUS_DIR / r.image)
        ref = load_masks(r.image).astype(bool)
        m = seg.predict(gray)
        pred = m.masks.astype(bool)
        rec = {"image": r.image, "fpdb_image": r.fpdb_image, "patient": r.patient, "ref_ctr": r.ctr,
               "ref_ctr_official": r.ctr_official, "ref_ctar": r.ctar, "pred_ctr": m.ctr, "pred_ctar": m.ctar,
               "confidence": round(m.confidence, 4), "heart_inside_thorax": round(m.heart_inside_thorax, 4)}
        for c, name in enumerate(CHANNELS):
            rec[f"dice_{name}"] = dice(pred[c], ref[c])
            rec[f"iou_{name}"] = iou(pred[c], ref[c])
            rec[f"hd95_{name}"] = hd95(pred[c], ref[c])
            f = (m.cardiac, m.thorax)[c]
            if f is not None:
                e_pred = ellipse_mask(gray.shape, f.cx, f.cy, f.semi_major, f.semi_minor, f.angle_deg)
                pre = "cardiac" if name == "cardiac" else "thorax"
                e_ref = ellipse_mask(gray.shape, getattr(r, f"{pre}_x"), getattr(r, f"{pre}_y"), getattr(r, f"{pre}_a"),
                                     getattr(r, f"{pre}_b"), getattr(r, f"{pre}_theta"))
                rec[f"ellipse_dice_{name}"] = dice(e_pred, e_ref)
            else:
                rec[f"ellipse_dice_{name}"] = float("nan")
        recs.append(rec)
        keep_for_fig[r.image] = (gray, m, ref)
    seconds = time.time() - t0
    df = pd.DataFrame(recs)
    ok = df.pred_ctr.notna()
    metrics = {"split": args.split, "images": len(df), "ctr_measured": int(ok.sum()),
               "checkpoint": Path(args.checkpoint).name, "checkpoint_epoch": seg.meta.get("epoch"),
               "image_size": seg.image_size, "device": str(seg.device),
               "seconds_per_image": round(seconds / len(df), 3), "structures": {}}
    for name in CHANNELS:
        metrics["structures"][name] = {
            k: {"mean": round(float(df[f"{k}_{name}"].mean()), 4), "sd": round(float(df[f"{k}_{name}"].std()), 4),
                "median": round(float(df[f"{k}_{name}"].median()), 4)}
            for k in ("dice", "iou", "ellipse_dice", "hd95")
        }
    d = df[ok]
    metrics["ctr"] = agreement(d.pred_ctr.to_numpy(), d.ref_ctr.to_numpy())
    metrics["ctr"]["p_ctr_percent"] = round(float(np.mean([ctr_precision(p, t) for p, t in zip(
        d.pred_ctr, d.ref_ctr, strict=True)]) * 100), 2)
    metrics["ctr"]["p_ctr_vs_official_toolkit_percent"] = round(float(np.mean([ctr_precision(p, t) for p, t in zip(
        d.pred_ctr, d.ref_ctr_official, strict=True)]) * 100), 2)
    metrics["ctr"]["ref_mean"] = round(float(d.ref_ctr.mean()), 4)
    metrics["ctar"] = agreement(d.pred_ctar.to_numpy(), d.ref_ctar.to_numpy())
    metrics["published_baseline_focus_unet"] = {
        "source": "FOCUS README / Zhang et al. MICCAI 2025 Table 1 (U-Net, mean +- SD of 10 runs, same test set)",
        "dice_cardiac": 0.8912, "dice_thorax": 0.9396, "hd95_cardiac_px": 25.63, "hd95_thorax_px": 32.74,
        "p_ctr_percent": 90.23}
    OUT.mkdir(exist_ok=True)
    (OUT / f"heart_{args.split}_metrics{args.tag}.json").write_text(json.dumps(metrics, indent=2))
    df.to_csv(OUT / f"heart_{args.split}_predictions{args.tag}.csv", index=False, float_format="%.5g")
    print(json.dumps(metrics, indent=2))

    if args.split != "test" or args.tag:
        return
    FIG.mkdir(parents=True, exist_ok=True)
    # examples: best, median and worst CTR error
    d = d.assign(err=(d.pred_ctr - d.ref_ctr).abs()).sort_values("err").reset_index(drop=True)
    picks = [("best", 0), ("median", len(d) // 2), ("worst", len(d) - 1)]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (label, i) in zip(axes, picks, strict=True):
        row = d.iloc[i]
        gray, m, ref = keep_for_fig[row.image]
        ax.imshow(overlay(gray, m.masks, ref, (m.cardiac, m.thorax)))
        ax.set_title(f"{label}: {Path(row.image).parts[0]}/{Path(row.image).name}\nCTR pred {row.pred_ctr:.3f} vs ref "
                     f"{row.ref_ctr:.3f} | Dice heart {row.dice_cardiac:.3f} thorax {row.dice_thorax:.3f}", fontsize=9)
        ax.axis("off")
    fig.suptitle("FOCUS test set: heart (red) and thorax (green) prediction with fitted ellipses; white = reference",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "heart_examples.png", dpi=150)
    plt.close(fig)

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    lim = [min(d.ref_ctr.min(), d.pred_ctr.min()) - 0.02, max(d.ref_ctr.max(), d.pred_ctr.max()) + 0.02]
    a.scatter(d.ref_ctr, d.pred_ctr, s=22, color="#d62728", alpha=0.8)
    a.plot(lim, lim, "k--", lw=1)
    a.set_xlim(lim)
    a.set_ylim(lim)
    a.set_xlabel("reference CTR (minor-axis ratio)")
    a.set_ylabel("predicted CTR")
    a.set_title(f"CTR agreement (n={len(d)}), r = {metrics['ctr']['pearson_r']:.3f}, "
                f"MAE = {metrics['ctr']['mae']:.4f}")
    mean = (d.pred_ctr + d.ref_ctr) / 2
    diff = d.pred_ctr - d.ref_ctr
    c = metrics["ctr"]
    b.scatter(mean, diff, s=22, color="#1f77b4", alpha=0.8)
    lines = ((c["bias"], "-", f"bias {c['bias']:+.4f}"), (c["loa_low"], "--", f"-1.96 SD {c['loa_low']:+.4f}"),
             (c["loa_high"], "--", f"+1.96 SD {c['loa_high']:+.4f}"))
    for v, ls, lab in lines:
        b.axhline(v, color="black", ls=ls, lw=1, label=lab)
    b.set_xlabel("mean of predicted and reference CTR")
    b.set_ylabel("predicted - reference")
    b.set_title("Bland-Altman")
    b.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "heart_ctr_agreement.png", dpi=150)
    plt.close(fig)
    print("Figures written to docs/figures/")


if __name__ == "__main__":
    main()
