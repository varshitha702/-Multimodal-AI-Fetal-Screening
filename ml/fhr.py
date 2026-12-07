"""Raw fetal heart rate (FHR) traces: loading, artefact handling and signal loss (Brief 4, M1a).

Input: an FHR trace in bpm sampled at a fixed rate (CTU-UHB: 4 Hz), from a WFDB record (`.hea` + `.dat`,
channel "FHR") or a CSV file (one FHR column, optionally a time column in seconds).

Artefact handling here is a **signal-processing step, not a clinical rule**; its limits are engineering choices,
documented in ADR-0013 and kept configurable:

* **missing** samples: 0 or NaN (CTU-UHB stores signal loss as 0; see docs/DATASET.md Part 5);
* **out of range**: outside `ArtefactConfig.valid_bpm` (default 50-240 bpm), i.e. values a CTG monitor would
  not report as a fetal heart rate (CTU-UHB has 1,719 non-zero samples below 50 bpm and 76 above 240 bpm);
* **jumps**: a sample more than `spike_bpm` away from the last accepted sample starts a candidate segment. The
  segment is accepted as a new level once `stable_s` of consecutive samples stay within `stable_bpm` of each other
  (a real, fast level change such as a deceleration), and rejected if the signal returns to the old level first
  or never settles (spikes, half/double counting, maternal-heart-rate capture). After a gap longer than
  `max_interp_gap_s` there is no reference level and the next sample is accepted as is.
* short gaps (≤ `max_interp_gap_s`) are linearly interpolated so that event detection sees a continuous trace;
  longer gaps stay missing and are never filled in.

Every result reports the percentages so the FIGO analysis (and the UI) can say how much of the trace was usable.
The FIGO 2015 features (baseline, variability, accelerations, decelerations, category) build on `CleanTrace`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_FS_HZ = 4.0


@dataclass(frozen=True)
class ArtefactConfig:
    valid_bpm: tuple[float, float] = (50.0, 240.0)
    spike_bpm: float = 25.0
    stable_s: float = 1.25
    stable_bpm: float = 10.0
    max_interp_gap_s: float = 5.0


DEFAULT_ARTEFACTS = ArtefactConfig()


@dataclass
class CleanTrace:
    fhr: np.ndarray          # bpm, NaN where no usable signal (after short-gap interpolation)
    fs: float
    raw: np.ndarray          # bpm as loaded, NaN for missing
    missing_pct: float       # 0 / NaN in the input
    artefact_pct: float      # out of range or spike, removed
    interpolated_pct: float  # short gaps filled
    usable_pct: float        # finite samples in `fhr`
    interpolated: np.ndarray | None = None  # bool mask of filled samples (variability must not use them)

    @property
    def duration_s(self) -> float:
        return self.fhr.size / self.fs

    def summary(self) -> dict:
        return {
            "duration_min": round(self.duration_s / 60, 2), "fs_hz": self.fs,
            "signal_loss_pct": round(self.missing_pct, 1), "artefact_pct": round(self.artefact_pct, 1),
            "interpolated_pct": round(self.interpolated_pct, 1), "usable_pct": round(self.usable_pct, 1),
        }


def load_fhr(path: Path, fs: float | None = None) -> tuple[np.ndarray, float]:
    """Load an FHR trace. WFDB: `path` is the .hea/.dat file or record name. CSV: one column of bpm values
    (header optional; a column named fhr/FHR is preferred), or `time_s,fhr`; `fs` from the time column, else the
    `fs` argument, else 4 Hz."""
    path = Path(path)
    if path.suffix.lower() in {".hea", ".dat", ""}:
        import wfdb

        rec = wfdb.rdrecord(str(path.with_suffix("")))
        if "FHR" not in rec.sig_name:
            raise ValueError(f"no FHR channel in {path.name}: {rec.sig_name}")
        return rec.p_signal[:, rec.sig_name.index("FHR")].astype(float), float(rec.fs)
    if path.suffix.lower() == ".csv":
        return _load_csv(path, fs)
    raise ValueError(f"unsupported FHR file type: {path.suffix!r} (use WFDB .hea/.dat or .csv)")


def _load_csv(path: Path, fs: float | None) -> tuple[np.ndarray, float]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    if not rows:
        raise ValueError("empty CSV")
    header = None
    try:
        [float(c) for c in rows[0]]
    except ValueError:
        header = [c.strip().lower() for c in rows[0]]
        rows = rows[1:]
    if not rows:
        raise ValueError("CSV has a header but no data")
    data = np.array([[float(c) if c.strip() else np.nan for c in r] for r in rows], dtype=float)
    if header and "fhr" in header:
        fhr = data[:, header.index("fhr")]
        tcol = next((header.index(n) for n in ("time_s", "time", "t") if n in header), None)
    elif data.shape[1] == 1:
        fhr, tcol = data[:, 0], None
    elif data.shape[1] == 2:
        fhr, tcol = data[:, 1], 0
    else:
        raise ValueError("CSV must have one FHR column, a column named 'fhr', or two columns time_s,fhr")
    if tcol is not None:
        dt = np.diff(data[:, tcol])
        if dt.size == 0 or np.any(dt <= 0) or np.ptp(dt) > 1e-3 * np.median(dt):
            raise ValueError("time column must be strictly increasing with a constant step")
        fs = 1.0 / float(np.median(dt))
    return fhr, float(fs or DEFAULT_FS_HZ)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index pairs of consecutive True values."""
    if mask.size == 0:
        return []
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def _reject_jumps(x: np.ndarray, fs: float, cfg: ArtefactConfig) -> np.ndarray:
    """Boolean mask of samples rejected by the jump rule (see the module docstring). NaNs are ignored."""
    reject = np.zeros(x.size, dtype=bool)
    need = max(1, int(round(cfg.stable_s * fs)))
    max_gap = int(round(cfg.max_interp_gap_s * fs))
    last = np.nan            # last accepted value
    last_i = -10**9          # its index
    cand: list[int] = []     # indices of the pending candidate segment
    for i in range(x.size):
        v = x[i]
        if not np.isfinite(v):
            continue
        if i - last_i > max_gap and not cand:
            last = np.nan    # long gap: no reference level
        if np.isnan(last) or abs(v - last) <= cfg.spike_bpm:
            reject[cand] = True          # signal came back: the candidate was an artefact
            cand = []
            last, last_i = v, i
            continue
        if cand and abs(v - x[cand[-1]]) > cfg.stable_bpm:
            reject[cand] = True          # candidate did not settle: drop it, start again here
            cand = []
        cand.append(i)
        seg = x[cand]
        if len(cand) >= need and seg.max() - seg.min() <= cfg.stable_bpm:
            cand = []                    # settled: accept as a new level
            last, last_i = v, i
    reject[cand] = True                  # unresolved at the end of the trace
    return reject


def clean_fhr(fhr: np.ndarray, fs: float = DEFAULT_FS_HZ, cfg: ArtefactConfig = DEFAULT_ARTEFACTS) -> CleanTrace:
    raw = np.asarray(fhr, dtype=float).copy()
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("FHR trace must be a non-empty 1-D array")
    if fs <= 0:
        raise ValueError("sampling rate must be positive")
    missing = ~np.isfinite(raw) | (raw == 0)
    raw[missing] = np.nan
    x = raw.copy()
    lo, hi = cfg.valid_bpm
    out_of_range = np.isfinite(x) & ((x < lo) | (x > hi))
    x[out_of_range] = np.nan

    spike = _reject_jumps(x, fs, cfg)
    x[spike] = np.nan

    interp = np.zeros_like(missing)
    max_gap = int(round(cfg.max_interp_gap_s * fs))
    for a, b in _runs(~np.isfinite(x)):
        if a > 0 and b < x.size and b - a <= max_gap:
            x[a:b] = np.interp(np.arange(a, b), [a - 1, b], [x[a - 1], x[b]])
            interp[a:b] = True

    n = raw.size
    return CleanTrace(
        fhr=x, fs=fs, raw=raw,
        missing_pct=100 * missing.sum() / n,
        artefact_pct=100 * (out_of_range | spike).sum() / n,
        interpolated_pct=100 * interp.sum() / n,
        usable_pct=100 * np.isfinite(x).sum() / n,
        interpolated=interp,
    )
