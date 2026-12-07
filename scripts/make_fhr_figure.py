"""Paper figure: one CTU-UHB first-stage FHR trace with the FIGO 2015 analysis marked (Brief 4, M1a).

    python scripts/make_fhr_figure.py [--record 1001] [--minutes 30]
    -> docs/paper_figures/fhr_trace_figo.png (300 dpi) and .pdf

Top panel: FHR (bpm) with the estimated baseline and the detected accelerations / decelerations (letter tags:
A acceleration, V variable-type, L late-type, P prolonged > 3 min). Bottom panel: uterine activity with the detected
contractions. Two panels sharing the time axis (not a dual-axis chart). Academic research prototype.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ml.ctu_uhb import parse_header_fields  # noqa: E402
from ml.fhr import clean_fhr  # noqa: E402
from ml.figo import analyse  # noqa: E402

# validated categorical slots (dataviz reference palette, light mode): blue, orange, aqua, yellow, magenta
BASELINE, VARIABLE, ACCEL, LATE, CONTRACTION = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
OUT = ROOT / "docs" / "paper_figures" / "fhr_trace_figo"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", default="1001")
    ap.add_argument("--minutes", type=float, default=30.0, help="last N minutes of the first stage")
    args = ap.parse_args(argv)
    import wfdb

    raw = ROOT / "data" / "raw" / "ctu-uhb"
    rec = wfdb.rdrecord(str(raw / args.record))
    hdr = parse_header_fields((raw / f"{args.record}.hea").read_text())
    s2 = int(hdr.get("Pos. II.st.", rec.sig_len))
    a = max(0, s2 - int(args.minutes * 60 * rec.fs))
    fhr, uc = rec.p_signal[a:s2, 0], rec.p_signal[a:s2, 1]
    trace = clean_fhr(fhr, rec.fs)
    res = analyse(trace, uc=uc, ga_weeks=hdr.get("Gest. weeks"))
    t = np.arange(fhr.size) / rec.fs / 60

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "font.family": "DejaVu Sans"})
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.2, 4.2), sharex=True, height_ratios=[3, 1],
                                  gridspec_kw={"hspace": 0.08})
    for e in res.accelerations + res.decelerations:
        if e.kind == "acceleration":
            color, tag = ACCEL, "A"
        else:
            color, tag = (LATE, "L") if e.shape == "late" else (VARIABLE, "V")
            if e.prolonged:
                tag = "P"
        ax.axvspan(e.start_s / 60, e.end_s / 60, color=color, alpha=0.28, lw=0,
                   hatch="////" if e.prolonged else None)
        ax.text((e.start_s + e.end_s) / 120, 196, tag, ha="center", va="top", fontsize=7, color=INK)
    ax.plot(t, trace.fhr, color=INK, lw=0.6, label="FHR (cleaned)")
    bmin = np.arange(res.baseline_per_min.size) + 0.5
    ax.plot(bmin, res.baseline_per_min, color=BASELINE, lw=2, label="FIGO baseline (10-min)")
    ax.axhspan(110, 160, color=GRID, alpha=0.5, lw=0, zorder=0)
    ax.set_ylim(60, 200)
    ax.set_ylabel("FHR (bpm)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)

    u = np.where(uc > 0, uc, np.nan)
    ax2.plot(t, u, color=INK, lw=0.6)
    for c0, c1 in res.contractions:
        ax2.axvspan(c0 / 60, c1 / 60, color=CONTRACTION, alpha=0.35, lw=0)
    ax2.set_ylabel("UC")
    ax2.set_xlabel(f"Time (min, last {args.minutes:.0f} min of first stage)")
    ax2.grid(axis="y", color=GRID, lw=0.6)
    ax2.spines[["top", "right"]].set_visible(False)

    handles = [plt.Line2D([], [], color=INK, lw=0.8, label="FHR"),
               plt.Line2D([], [], color=BASELINE, lw=2, label="Baseline"),
               Patch(color=GRID, label="Normal range 110–160"),
               Patch(color=ACCEL, alpha=0.5, label="A acceleration"),
               Patch(color=VARIABLE, alpha=0.5, label="V variable-type decel."),
               Patch(color=LATE, alpha=0.5, label="L late-type decel."),
               Patch(facecolor="white", edgecolor=INK2, hatch="////", label="P prolonged > 3 min"),
               Patch(color=CONTRACTION, alpha=0.5, label="Contraction")]
    ax.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.0))
    f = res.features
    cat = res.category or "not assessable"
    ax.set_title(f"CTU-UHB {args.record}: baseline {f['baseline_bpm']:.0f} bpm, "
                 f"variability {f['variability_bpm']} bpm, FIGO: {cat}", fontsize=8, color=INK, pad=34)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".pdf"), bbox_inches="tight")
    print(OUT.with_suffix(".png"), cat, res.reasons)


if __name__ == "__main__":
    main()
