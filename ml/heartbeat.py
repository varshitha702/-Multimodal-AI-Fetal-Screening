"""Fetal heart rate (FHR) from a recording: abdominal ECG or phonocardiogram (Brief 4, M2).

Signal processing only (no training), so every step can be explained:

* Abdominal ECG (`fhr_from_abdominal`): band-pass each channel, find the maternal QRS complexes on the combined
  channels, subtract an average maternal beat around each one, then read the fetal rate from the periodicity of
  the residual's QRS-band envelope.
* Phonocardiogram (`fhr_from_pcg`): band-pass the heart-sound band, take the envelope, read the rate from its
  periodicity.

Both report one rate per 10-s window (the SUFHSDB CTG reference is a 10-s average), from the autocorrelation peak
of the envelope inside the search band, with the peak height as a quality value; windows below `min_quality` get
no estimate (reported as coverage). All numbers in `HeartbeatConfig` are engineering parameters chosen on the
development records only, not clinical thresholds. Academic research prototype, not a medical device.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt


@dataclass(frozen=True)
class HeartbeatConfig:
    window_s: float = 10.0
    search_bpm: tuple[float, float] = (80.0, 220.0)   # FHR search band for the periodicity peak
    min_quality: float = 0.4                          # no estimate below this peak height (chosen on dev records)
    env_fs: float = 100.0                             # envelope sample rate
    # abdominal ECG
    ecg_band_hz: tuple[float, float] = (5.0, 45.0)
    fqrs_band_hz: tuple[float, float] = (10.0, 40.0)
    maternal_min_rr_s: float = 0.33                   # maternal peaks at most 180 bpm
    maternal_window_s: tuple[float, float] = (0.25, 0.45)   # removed before / after each maternal R peak
    maternal_template_beats: int = 20
    # phonocardiogram
    pcg_band_hz: tuple[float, float] = (80.0, 400.0)   # dev: 15-120 Hz is swamped by maternal / low-frequency noise


DEFAULT = HeartbeatConfig()


@dataclass
class WindowRate:
    start_s: float
    bpm: float | None
    quality: float
    channel: int | None = None


@dataclass
class FhrEstimate:
    windows: list[WindowRate]
    maternal_peaks: np.ndarray = field(default_factory=lambda: np.zeros(0, int))

    @property
    def coverage(self) -> float:
        return float(np.mean([w.bpm is not None for w in self.windows])) if self.windows else 0.0


# ---------------------------------------------------------------- helpers
def bandpass(x: np.ndarray, fs: float, band: tuple[float, float], order: int = 3) -> np.ndarray:
    sos = butter(order, [band[0], min(band[1], 0.45 * fs)], btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, np.asarray(x, dtype=float), axis=0)


def envelope(x: np.ndarray, fs: float, env_fs: float) -> np.ndarray:
    """Energy envelope: rectified signal, smoothed over ~40 ms and resampled to env_fs."""
    e = np.abs(np.asarray(x, dtype=float))
    k = max(1, int(round(0.04 * fs)))
    e = np.convolve(e, np.ones(k) / k, mode="same")
    step = fs / env_fs
    idx = np.arange(0, e.size, step).astype(int)
    return e[idx]


def periodicity_bpm(env: np.ndarray, env_fs: float, search_bpm: tuple[float, float]) -> tuple[float | None, float]:
    """Beat rate (bpm) from the normalised autocorrelation of an envelope, and the peak height (quality).

    A regular beat gives peaks at the beat period and at every multiple of it, all about equally high, so the
    fundamental is the **shortest** lag in the search band whose peak is within 90 % of the highest one. (The
    first version took the longest such lag and halved the rate of fast fetal hearts: see MODEL_CARD, M2.)
    Faster components (QRS/T, S1/S2 at < 0.27 s) fall outside the band.
    """
    x = env - env.mean()
    n = x.size
    if n < 4 or not np.any(x):
        return None, 0.0
    ac = np.correlate(x, x, mode="full")[n - 1:]
    ac = ac / ac[0] / (1 - np.arange(n) / n)            # unbiased, normalised
    lo = int(np.floor(60.0 / search_bpm[1] * env_fs))
    hi = int(np.ceil(60.0 / search_bpm[0] * env_fs))
    if hi >= n - 1:
        return None, 0.0
    seg = ac[lo:hi + 1]
    peaks, _ = find_peaks(seg)
    if peaks.size == 0:
        return None, 0.0
    top = seg[peaks].max()
    best = lo + int(peaks[np.flatnonzero(seg[peaks] >= top - 0.1 * abs(top))[0]])
    # parabolic interpolation around the peak
    if 0 < best < n - 1:
        y0, y1, y2 = ac[best - 1], ac[best], ac[best + 1]
        den = y0 - 2 * y1 + y2
        lag = best + (0.5 * (y0 - y2) / den if den else 0.0)
    else:
        lag = float(best)
    return 60.0 * env_fs / lag, float(ac[best])


def windowed_rates(envs: np.ndarray, env_fs: float, cfg: HeartbeatConfig) -> list[WindowRate]:
    """envs: (samples, channels). Per window, the channel with the clearest periodicity wins."""
    envs = np.atleast_2d(envs.T).T
    w = int(cfg.window_s * env_fs)
    out = []
    for s in range(0, envs.shape[0] - w + 1, w):
        best = WindowRate(s / env_fs, None, 0.0, None)
        for c in range(envs.shape[1]):
            bpm, q = periodicity_bpm(envs[s:s + w, c], env_fs, cfg.search_bpm)
            if bpm is not None and q > best.quality:
                best = WindowRate(s / env_fs, bpm, q, c)
        if best.quality < cfg.min_quality:
            best = WindowRate(best.start_s, None, best.quality, best.channel)
        out.append(best)
    return out


# ---------------------------------------------------------------- abdominal ECG
def maternal_peaks(x: np.ndarray, fs: float, cfg: HeartbeatConfig = DEFAULT) -> np.ndarray:
    """Maternal R peaks on the combined channels (the maternal QRS dominates abdominal leads)."""
    z = x / (np.median(np.abs(x), axis=0) + 1e-12)
    energy = np.sum(z**2, axis=1)
    k = max(1, int(0.05 * fs))
    energy = np.convolve(energy, np.ones(k) / k, mode="same")
    peaks, _ = find_peaks(energy, distance=int(cfg.maternal_min_rr_s * fs), height=np.percentile(energy, 90))
    return peaks


def suppress_maternal(x: np.ndarray, fs: float, cfg: HeartbeatConfig = DEFAULT) -> tuple[np.ndarray, np.ndarray]:
    """Subtract a running median maternal beat (least-squares scaled) around every maternal R peak."""
    x = np.array(x, dtype=float, copy=True)
    peaks = maternal_peaks(x, fs, cfg)
    b, a = int(cfg.maternal_window_s[0] * fs), int(cfg.maternal_window_s[1] * fs)
    peaks = peaks[(peaks - b >= 0) & (peaks + a <= x.shape[0])]
    if peaks.size == 0:
        return x, peaks
    beats = np.stack([x[p - b:p + a] for p in peaks])          # (beats, window, channels)
    half = cfg.maternal_template_beats // 2
    residual = x.copy()
    for i, p in enumerate(peaks):
        lo, hi = max(0, i - half), min(len(peaks), i + half + 1)
        tmpl = np.median(beats[lo:hi], axis=0)
        seg = x[p - b:p + a]
        scale = np.sum(seg * tmpl, axis=0) / (np.sum(tmpl * tmpl, axis=0) + 1e-12)
        residual[p - b:p + a] = seg - scale * tmpl
    return residual, peaks


def fhr_from_abdominal(x: np.ndarray, fs: float, cfg: HeartbeatConfig = DEFAULT) -> FhrEstimate:
    """x: (samples, channels) abdominal ECG. Returns one FHR estimate per window."""
    x = np.atleast_2d(np.asarray(x, dtype=float).T).T
    if x.shape[0] < cfg.window_s * fs:
        raise ValueError("recording shorter than one window")
    filt = bandpass(x, fs, cfg.ecg_band_hz)
    residual, mp = suppress_maternal(filt, fs, cfg)
    fq = bandpass(residual, fs, cfg.fqrs_band_hz)
    envs = np.stack([envelope(fq[:, c], fs, cfg.env_fs) for c in range(fq.shape[1])], axis=1)
    return FhrEstimate(windowed_rates(envs, cfg.env_fs, cfg), mp)


# ---------------------------------------------------------------- phonocardiogram
def fhr_from_pcg(x: np.ndarray, fs: float, cfg: HeartbeatConfig = DEFAULT) -> FhrEstimate:
    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("PCG must be a single channel")
    if x.size < cfg.window_s * fs:
        raise ValueError("recording shorter than one window")
    env = envelope(bandpass(x, fs, cfg.pcg_band_hz), fs, cfg.env_fs)
    return FhrEstimate(windowed_rates(env[:, None], cfg.env_fs, cfg))


# ---------------------------------------------------------------- reference and scoring
def reference_rates(beats_s: np.ndarray, n_windows: int, cfg: HeartbeatConfig = DEFAULT,
                    valid: np.ndarray | None = None, min_span: float = 0.8) -> list[float | None]:
    """Mean FHR per window from reference beat times: 60 / mean RR of consecutive valid beats inside the window.

    A window has a reference only if its valid intervals cover >= min_span of it and every interval is within
    50-240 bpm (otherwise a missed / doubled annotation would corrupt the mean)."""
    t = np.asarray(beats_s, dtype=float)
    ok = np.ones(t.size, bool) if valid is None else np.asarray(valid, bool)
    out: list[float | None] = []
    for k in range(n_windows):
        s, e = k * cfg.window_s, (k + 1) * cfg.window_s
        i = np.flatnonzero((t >= s) & (t < e))
        if i.size < 2:
            out.append(None)
            continue
        pairs = [(a, b) for a, b in zip(i[:-1], i[1:], strict=True) if ok[a] and ok[b]]
        rr = np.array([t[b] - t[a] for a, b in pairs])
        if rr.size == 0 or rr.sum() < min_span * cfg.window_s or np.any((rr < 0.25) | (rr > 1.2)):
            out.append(None)
            continue
        out.append(60.0 / rr.mean())
    return out


def score(est: list[float | None], ref: list[float | None]) -> dict:
    """bpm errors on windows that have both a reference and an estimate; coverage over referenced windows."""
    pairs = [(e, r) for e, r in zip(est, ref, strict=False) if r is not None]
    both = np.array([(e, r) for e, r in pairs if e is not None], dtype=float).reshape(-1, 2)
    if both.size == 0:
        return {"windows_with_reference": len(pairs), "estimated": 0, "coverage": 0.0}
    d = both[:, 0] - both[:, 1]
    return {"windows_with_reference": len(pairs), "estimated": int(len(both)),
            "coverage": len(both) / len(pairs), "mae_bpm": float(np.mean(np.abs(d))),
            "within_5_bpm": float(np.mean(np.abs(d) <= 5)), "bias_bpm": float(d.mean()),
            "loa_bpm": [float(d.mean() - 1.96 * d.std(ddof=1)) if len(d) > 1 else float("nan"),
                        float(d.mean() + 1.96 * d.std(ddof=1)) if len(d) > 1 else float("nan")]}
