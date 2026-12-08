"""Evaluate the M2 heartbeat estimators (ml/heartbeat.py) on development and held-out recordings.

    python -m ml.evaluate_heartbeat    # -> outputs/heartbeat_metrics.json, outputs/heartbeat_windows.csv,
                                       #    docs/paper_figures/heartbeat_bland_altman.png/.pdf

Abdominal ECG (Matonia et al., Sci Data 7:200, 2020, figshare doi:10.6084/m9.figshare.10311029, CC0):
* development: B2 labour records 01, 02, 07, 10, 11 = the five PhysioNet adfecgdb recordings (identical annotated
  beat intervals, checked), the only data looked at while choosing parameters;
* held-out test 1: the other seven B2 labour records (reference: R peaks of the direct scalp FECG, expert verified);
* held-out test 2: B1 pregnancy records 01-10, 32-42 weeks (reference: fetal R peaks, only those flagged 1 =
  "verified by an expert"; the paper also says B1 lacked full expert verification, so this reference is weaker).
Columns 1-4 of `*_abSignals_*.txt` (the four filtered abdominal leads) are the input; columns 5-8 are the
dataset's own maternal-suppressed signals and are not used.

Phonocardiogram (SUFHSDB): subjects with odd numbers = development, even = held-out test (twins share a
subject number). Reference: the spreadsheet's CTG average per 10 s, assumed to start with the recording (checked
here by shifting the reference ±1 window). Academic research prototype, not a medical device.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from ml.heartbeat import DEFAULT, fhr_from_abdominal, fhr_from_pcg, reference_rates, score  # noqa: E402
from ml.heartbeat_data import parse_ctg_cell, sufhsdb_record_name  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MATONIA = ROOT / "data" / "raw" / "matonia" / "extracted" / "Data Records"
SUFHSDB = ROOT / "data" / "raw" / "sufhsdb"
OUT = ROOT / "outputs"
FIG = ROOT / "docs" / "paper_figures" / "heartbeat_bland_altman"
B2_DEV = ["01", "02", "07", "10", "11"]
B2_TEST = ["03", "04", "05", "06", "08", "09", "12"]
B1_TEST = [f"{i:02d}" for i in range(1, 11)]
FS_ABDOMINAL = 500.0


def read_abdominal(path: Path) -> np.ndarray:
    return pd.read_csv(path, sep="\t", header=None, decimal=",").to_numpy(float)[:, :4]


def ecg_record(dataset: str, rec: str) -> list[dict]:
    if dataset == "B2":
        d = MATONIA / "B2_Labour_dataset" / f"B2_Labour_{rec}"
        x = read_abdominal(d / f"B2_abSignals_{rec}.txt")
        beats, valid = np.loadtxt(d / f"B2_Fetal_R_{rec}.txt") / 1000.0, None      # direct FECG at 1 kHz
    else:
        d = MATONIA / "B1_Pregnancy_dataset" / f"B1_Pregnancy_{rec}"
        x = read_abdominal(d / f"B1_abSignals_{rec}.txt")
        r = np.loadtxt(d / f"B1_Fetal_R_{rec}.txt")
        beats, valid = r[:, 0] / FS_ABDOMINAL, r[:, 1] == 1
    est = fhr_from_abdominal(x, FS_ABDOMINAL)
    ref = reference_rates(beats, len(est.windows), valid=valid)
    return [{"dataset": dataset, "record": rec, "window": k, "est_bpm": w.bpm, "quality": w.quality,
             "ref_bpm": r} for k, (w, r) in enumerate(zip(est.windows, ref, strict=True))]


def pcg_records() -> list[dict]:
    import wfdb
    from scipy.signal import resample_poly

    sheet = pd.read_excel(SUFHSDB / "FetalPCGSpreadsheet.xlsx")
    col = next(c for c in sheet.columns if str(c).startswith("CTG Heart-rate"))
    sheet = sheet[sheet["Subject ID"].notna()]
    names = set((SUFHSDB / "RECORDS").read_text().split())
    rows = []
    for sid, cell in zip(sheet["Subject ID"], sheet[col], strict=True):
        ref, name = parse_ctg_cell(cell), sufhsdb_record_name(sid)
        if name not in names or not any(v is not None for v in ref):
            continue
        part = "dev" if int(re.match(r"f(\d+)", name)[1]) % 2 else "test"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            r = wfdb.rdrecord(str(SUFHSDB / name))
        x, fs = r.p_signal[:, 0], float(r.fs)
        q = int(fs // 2000)
        if q > 1:                                   # 8 / 16 kHz -> 2 kHz; the band of interest ends at 400 Hz
            x, fs = resample_poly(x, 1, q), fs / q
        est = fhr_from_pcg(x, fs)
        for k, w in enumerate(est.windows):
            rows.append({"dataset": f"SUFHSDB-{part}", "record": name, "window": k, "est_bpm": w.bpm,
                         "quality": w.quality, "ref_bpm": ref[k] if k < len(ref) else None})
    return rows


def pooled(df: pd.DataFrame) -> dict:
    s = score([None if pd.isna(v) else v for v in df.est_bpm], [None if pd.isna(v) else v for v in df.ref_bpm])
    s["records"] = int(df.record.nunique())
    per = []
    for _, g in df.groupby("record"):
        r = score([None if pd.isna(v) else v for v in g.est_bpm], [None if pd.isna(v) else v for v in g.ref_bpm])
        if "mae_bpm" in r:
            per.append(r["mae_bpm"])
    s["per_record_mae_median"] = float(np.median(per)) if per else None
    s["per_record_mae_range"] = [float(min(per)), float(max(per))] if per else None
    return s


def alignment_check(df: pd.DataFrame) -> dict:
    """MAE when the SUFHSDB reference is shifted by -1 / 0 / +1 window; the true alignment should be the smallest."""
    out = {}
    for shift in (-1, 0, 1):
        d = []
        for _, g in df.groupby("record"):
            est = g.sort_values("window").est_bpm.to_numpy(float)
            ref = g.sort_values("window").ref_bpm.to_numpy(float)
            for k in range(len(est)):
                j = k + shift
                if 0 <= j < len(ref) and np.isfinite(est[k]) and np.isfinite(ref[j]):
                    d.append(abs(est[k] - ref[j]))
        out[str(shift)] = {"windows": len(d), "mae_bpm": float(np.mean(d))}
    return out


def plot(panels: dict) -> None:
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.2), sharey=True)
    for ax, (title, df) in zip(np.atleast_1d(axes), panels.items(), strict=True):
        m = df.dropna(subset=["est_bpm", "ref_bpm"])
        mean, diff = (m.est_bpm + m.ref_bpm) / 2, m.est_bpm - m.ref_bpm
        bias, sd = diff.mean(), diff.std(ddof=1)
        ax.scatter(mean, diff, s=10, color="#257de0", alpha=0.6, linewidths=0)
        for y, ls, lab in ((bias, "-", f"bias {bias:+.1f}"), (bias - 1.96 * sd, "--", f"{bias - 1.96 * sd:+.1f}"),
                           (bias + 1.96 * sd, "--", f"{bias + 1.96 * sd:+.1f}")):
            ax.axhline(y, color="#555555", lw=1, ls=ls)
            ax.text(mean.max(), y, f" {lab}", va="bottom", ha="right", fontsize=7)
        ax.set_title(f"{title}\n(n = {len(m)} windows of 10 s)", fontsize=8)
        ax.set_xlabel("Mean of estimate and reference (bpm)", fontsize=8)
        ax.grid(color="#e6e6e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=7)
    np.atleast_1d(axes)[0].set_ylabel("Estimate - reference (bpm)", fontsize=8)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(FIG.with_suffix(".pdf"), bbox_inches="tight")


def main() -> None:
    rows = []
    for rec in B2_DEV + B2_TEST:
        rows += ecg_record("B2", rec)
    for rec in B1_TEST:
        rows += ecg_record("B1", rec)
    rows += pcg_records()
    df = pd.DataFrame(rows)
    df.loc[(df.dataset == "B2") & df.record.isin(B2_DEV), "dataset"] = "ECG-dev (B2 = adfecgdb)"
    df.loc[df.dataset == "B2", "dataset"] = "ECG-test labour (B2)"
    df.loc[df.dataset == "B1", "dataset"] = "ECG-test pregnancy (B1)"
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "heartbeat_windows.csv", index=False)
    metrics = {"config": DEFAULT.__dict__, "window_s": DEFAULT.window_s,
               "results": {name: pooled(g) for name, g in df.groupby("dataset")},
               "sufhsdb_alignment_check_test": alignment_check(df[df.dataset == "SUFHSDB-test"])}
    (OUT / "heartbeat_metrics.json").write_text(json.dumps(metrics, indent=2, default=list))
    plot({"Abdominal ECG, labour (7 held-out)": df[df.dataset == "ECG-test labour (B2)"],
          "Abdominal ECG, pregnancy (10 held-out)": df[df.dataset == "ECG-test pregnancy (B1)"],
          "Heart sounds, SUFHSDB (held-out half)": df[df.dataset == "SUFHSDB-test"]})
    print(json.dumps(metrics["results"], indent=2), json.dumps(metrics["sufhsdb_alignment_check_test"], indent=2))


if __name__ == "__main__":
    main()
