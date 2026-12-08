"""Uploaded recordings → module results for a visit (Brief 4, M6c).

* CTG trace (CSV) → M1: artefact cleaning (`ml/fhr.py`) and the FIGO 2015 analysis (`ml/figo.py`).
  Columns: `fhr` (bpm), optional `uc` (contractions) and `time_s`; or headerless `fhr` / `time_s,fhr` (as
  `ml.fhr.load_fhr`). Sample rate from the time column, else the `fs_hz` form field, else 4 Hz. At least 10 minutes:
  FIGO estimates the baseline over 10-minute windows (FIGO 2015, 4.1.1).
* Heartbeat recording → M2 (`ml/heartbeat.py`): abdominal ECG as CSV (one column per channel, `fs_hz` required) or a
  heart-sound (PCG) WAV file. At least one 10-s window.

Parsing errors raise `InvalidRecordingError` (HTTP 400). Academic research prototype, not a medical device.
"""
from __future__ import annotations

import csv
import io
import tempfile
from pathlib import Path

import numpy as np

from backend.app.core.errors import InvalidRecordingError
from ml.fhr import load_fhr
from ml.heartbeat import DEFAULT as HB
from ml.heartbeat import FhrEstimate, fhr_from_abdominal, fhr_from_pcg

MIN_CTG_MINUTES = 10.0          # FIGO 2015 4.1.1: baseline over 10-minute periods
FS_RANGE_HZ = (1.0, 48_000.0)
PCG_TARGET_FS_HZ = 2000.0       # as ml/evaluate_heartbeat.py: 8 / 16 kHz audio -> 2 kHz (band ends at 400 Hz)


def _text(data: bytes) -> str:
    if not data:
        raise InvalidRecordingError("The uploaded file is empty")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidRecordingError("The file is not a text CSV file") from exc


def _check_fs(fs: float | None) -> None:
    if fs is not None and not FS_RANGE_HZ[0] <= fs <= FS_RANGE_HZ[1]:
        raise InvalidRecordingError(f"Sample rate must be between {FS_RANGE_HZ[0]:g} and {FS_RANGE_HZ[1]:g} Hz")


# ---------------------------------------------------------------- CTG
def read_ctg_csv(data: bytes, fs_hz: float | None) -> tuple[np.ndarray, np.ndarray | None, float]:
    """(fhr, uc or None, fs)."""
    text = _text(data)
    _check_fs(fs_hz)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "trace.csv"
        p.write_text(text, encoding="utf-8")
        try:
            fhr, fs = load_fhr(p, fs_hz)
        except ValueError as exc:
            raise InvalidRecordingError(f"CTG trace: {exc}") from exc
    rows = [r for r in csv.reader(io.StringIO(text)) if r and any(c.strip() for c in r)]
    header = [c.strip().lower() for c in rows[0]]
    uc = None
    if "uc" in header:
        i = header.index("uc")
        try:
            uc = np.array([float(r[i]) if i < len(r) and r[i].strip() else np.nan for r in rows[1:]])
        except ValueError as exc:
            raise InvalidRecordingError("CTG trace: the uc column must be numeric") from exc
    _check_fs(fs)
    return fhr, uc, fs


def analyse_ctg(fhr: np.ndarray, uc: np.ndarray | None, fs: float, ga_weeks: float | None) -> tuple[dict, dict]:
    """(columns for ModuleResult, payload)."""
    from ml.fhr import clean_fhr
    from ml.figo import analyse

    minutes = fhr.size / fs / 60
    if minutes < MIN_CTG_MINUTES:
        raise InvalidRecordingError(f"CTG trace is {minutes:.1f} minutes; at least {MIN_CTG_MINUTES:g} minutes are "
                                    "needed (FIGO 2015 estimates the baseline over 10-minute periods)")
    trace = clean_fhr(fhr, fs)
    r = analyse(trace, uc=uc, ga_weeks=ga_weeks)
    category = r.category or "not_assessable"
    summary = trace.summary()
    cols = {"figo_category": category, "fhr_baseline_bpm": r.baseline_bpm,
            "signal_loss_pct": summary["signal_loss_pct"]}
    payload = {"trace": summary, "figo_category": category, "reasons": r.reasons, "not_assessed": r.not_assessed,
               "baseline_bpm": r.baseline_bpm, "variability_bpm": r.variability_bpm,
               "accelerations": len(r.accelerations), "decelerations": len(r.decelerations),
               "contractions": len(r.contractions), "uc_channel": uc is not None,
               "baseline_per_min": [None if not np.isfinite(b) else round(float(b), 1) for b in r.baseline_per_min],
               "reference": "FIGO 2015 intrapartum CTG consensus, Table 1 (ml/figo.py)"}
    return cols, payload


# ---------------------------------------------------------------- heartbeat
def read_abdominal_csv(data: bytes) -> np.ndarray:
    """(samples, channels). Header optional; a column named time / time_s / t is dropped."""
    rows = [r for r in csv.reader(io.StringIO(_text(data))) if r and any(c.strip() for c in r)]
    header = None
    try:
        [float(c) for c in rows[0]]
    except ValueError:
        header = [c.strip().lower() for c in rows[0]]
        rows = rows[1:]
    if not rows:
        raise InvalidRecordingError("Abdominal ECG: no data rows")
    try:
        x = np.array([[float(c) for c in r] for r in rows], dtype=float)
    except ValueError as exc:
        raise InvalidRecordingError("Abdominal ECG: every value must be numeric (no gaps)") from exc
    if header:
        keep = [i for i, h in enumerate(header) if h not in {"time", "time_s", "t"}]
        x = x[:, keep]
    if x.ndim != 2 or x.shape[1] == 0 or not np.isfinite(x).all():
        raise InvalidRecordingError("Abdominal ECG: expected one numeric column per channel")
    return x


def read_wav(data: bytes) -> tuple[np.ndarray, float]:
    """First channel, down-sampled to about 2 kHz like the M2 validation (ml/evaluate_heartbeat.py)."""
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    if not data:
        raise InvalidRecordingError("The uploaded file is empty")
    try:
        fs, x = wavfile.read(io.BytesIO(data))
    except (ValueError, EOFError) as exc:
        raise InvalidRecordingError("The file is not a valid WAV file") from exc
    x = np.asarray(x, dtype=float)
    if x.ndim == 2:
        x = x[:, 0]                               # first channel, as in the validation
    fs = float(fs)
    _check_fs(fs)
    q = int(fs // PCG_TARGET_FS_HZ)
    if q > 1:
        x, fs = resample_poly(x, 1, q), fs / q
    return x, fs


def analyse_heartbeat(kind: str, data: bytes, fs_hz: float | None) -> tuple[dict, dict]:
    if kind == "abdominal_ecg":
        if fs_hz is None:
            raise InvalidRecordingError("Abdominal ECG: give the sample rate (fs_hz)")
        _check_fs(fs_hz)
        x, fs = read_abdominal_csv(data), fs_hz
        fn = fhr_from_abdominal
    else:
        x, fs = read_wav(data)
        fn = fhr_from_pcg
    try:
        est: FhrEstimate = fn(x, fs)
    except ValueError as exc:
        raise InvalidRecordingError(f"Heartbeat recording: {exc} ({HB.window_s:g} s)") from exc
    rates = [w.bpm for w in est.windows if w.bpm is not None]
    median = float(np.median(rates)) if rates else None
    cols = {"fhr_bpm": median, "fhr_coverage": est.coverage}
    payload = {"kind": kind, "fs_hz": fs, "duration_s": round(x.shape[0] / fs, 1), "window_s": HB.window_s,
               "windows": [{"start_s": w.start_s, "bpm": None if w.bpm is None else round(w.bpm, 1),
                            "quality": round(w.quality, 3)} for w in est.windows],
               "fhr_bpm_median": median, "coverage": est.coverage,
               "maternal_peaks": int(est.maternal_peaks.size),
               "method": "envelope periodicity per 10-s window (ml/heartbeat.py, MODEL_CARD M2)"}
    return cols, payload


# ---------------------------------------------------------------- ultrasound
def strip_images(obj):
    """Drop the base64 images from a response before it is stored (they are large and can be recomputed)."""
    if isinstance(obj, dict):
        return {k: strip_images(v) for k, v in obj.items() if not k.endswith("_base64")}
    if isinstance(obj, list):
        return [strip_images(v) for v in obj]
    return obj
