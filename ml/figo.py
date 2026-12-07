"""FIGO 2015 intrapartum CTG analysis of a raw FHR (+ optional UC) trace (Brief 4, M1a).

Source of every clinical threshold below (quoted, with journal page):
    Ayres-de-Campos D, Spong CY, Chandraharan E; FIGO Intrapartum Fetal Monitoring Expert Consensus Panel.
    "FIGO consensus guidelines on intrapartum fetal monitoring: Cardiotocography."
    Int J Gynaecol Obstet 2015;131(1):13-24. doi:10.1016/j.ijgo.2015.06.020.  ("FIGO" below)

FIGO defines the features in words; it does not give an algorithm. Where we had to choose how to measure
something, the choice is marked **[impl]** and documented in docs/adr/0013-fhr-signal-analysis.md. Those choices
are engineering parameters, not clinical thresholds, and live in `AnalysisConfig`.

What is NOT assessed (reported as such, never as normal):
* sinusoidal pattern (FIGO 4.1.5) - not implemented, no labelled data to validate a detector;
* early decelerations (FIGO 4.1.4: "shallow, short-lasting ... coincident with contractions") - "shallow" and
  "short" have no numbers, so they are not separated; a gradual early deceleration is labelled late-type
  (conservative: it can over-call, never under-call);
* repetitive decelerations when there is no usable contraction (UC) signal.

Academic research prototype, not a medical device.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ml.fhr import CleanTrace, _runs

# ---------------------------------------------------------------- FIGO thresholds (cited, unit-tested)
# FIGO 4.1.1 Baseline, p.16: "estimated in time periods of 10 minutes"
BASELINE_WINDOW_MIN = 10
# FIGO 4.1.1, p.16: "Normal baseline: a value between 110 and 160 bpm."
NORMAL_BASELINE_BPM = (110.0, 160.0)
# FIGO 4.1.1, p.16: "Tachycardia: a baseline value above 160 bpm lasting more than 10 minutes."
# "Bradycardia: a baseline value below 110 bpm lasting more than 10 minutes."
BRADY_TACHY_MIN_DURATION_MIN = 10
# FIGO Table 1, p.22, Pathological / Baseline: "<100 bpm"
PATHOLOGICAL_BASELINE_BPM = 100.0
# FIGO 4.1.2 Variability, p.16: "the average bandwidth amplitude of the signal in 1-minute segments"
VARIABILITY_SEGMENT_S = 60
# FIGO 4.1.2, p.16: "Normal variability: a bandwidth amplitude of 5-25 bpm."
NORMAL_VARIABILITY_BPM = (5.0, 25.0)
# FIGO 4.1.2, p.16: "Reduced variability: a bandwidth amplitude below 5 bpm for more than 50 minutes in baseline
# segments, or for more than 3 minutes during decelerations"
REDUCED_VAR_BASELINE_MIN = 50
REDUCED_VAR_DECEL_MIN = 3
# FIGO 4.1.2, p.18: "Increased variability (saltatory pattern): a bandwidth value exceeding 25 bpm lasting more
# than 30 minutes"
INCREASED_VAR_MIN = 30
# FIGO 4.1.3 Accelerations, p.18: "Abrupt (onset to peak in less than 30 seconds) increases in FHR above the
# baseline, of more than 15 bpm in amplitude, and lasting more than 15 seconds but less than 10 minutes."
ACCEL_AMPLITUDE_BPM = 15.0
ACCEL_MIN_DURATION_S = 15.0
ACCEL_MAX_DURATION_S = 600.0
ACCEL_MAX_ONSET_TO_PEAK_S = 30.0
# FIGO 4.1.3, p.18: "Before 32 weeks of gestation, their amplitude and frequency may be lower (10 seconds and
# 10 bpm of amplitude)."
PRETERM_ACCEL_GA_WEEKS = 32
PRETERM_ACCEL_AMPLITUDE_BPM = 10.0
PRETERM_ACCEL_MIN_DURATION_S = 10.0
# FIGO 4.1.4 Decelerations, p.18: "Decreases in the FHR below the baseline, of more than 15 bpm in amplitude, and
# lasting more than 15 seconds."
DECEL_AMPLITUDE_BPM = 15.0
DECEL_MIN_DURATION_S = 15.0
# FIGO 4.1.4, p.18 (late): "Gradual onset and return occurs when more than 30 seconds elapses between the
# beginning/end of a deceleration and its nadir." (variable: "onset to nadir in less than 30 seconds")
GRADUAL_S = 30.0
# FIGO 4.1.4, p.18 (late): "In the presence of a tracing with no accelerations and reduced variability, the
# definition of late decelerations also includes those with an amplitude of 10-15 bpm."
LATE_LOW_AMPLITUDE_BPM = 10.0
# FIGO 4.1.4, p.18: "Prolonged decelerations: lasting more than 3 minutes."
PROLONGED_DECEL_S = 180.0
# FIGO Table 1, p.22, Pathological / Decelerations: "one prolonged deceleration with >5 min"
PATHOLOGICAL_PROLONGED_S = 300.0
# FIGO 4.1.8 Contractions, p.20: "bell-shaped gradual increases in the uterine activity signal followed by
# roughly symmetric decreases, with 45-120 seconds in total duration."
CONTRACTION_DURATION_S = (45.0, 120.0)
# FIGO Table 1 footnote b, p.22: "Decelerations are repetitive in nature when they are associated with more than
# 50% of uterine contractions"
REPETITIVE_FRACTION = 0.5
# FIGO Table 1, p.22, Pathological / Decelerations: "Repetitive late or prolonged decelerations during >30 min or
# 20 min if reduced variability"
REPETITIVE_WINDOW_MIN = 30
REPETITIVE_WINDOW_REDUCED_VAR_MIN = 20
# FIGO 4.1.8, p.20: "Tachysystole ... more than five contractions in 10 minutes, in two successive 10-minute
# periods, or averaged over a 30-minute period."
TACHYSYSTOLE_PER_10MIN = 5


@dataclass(frozen=True)
class AnalysisConfig:
    """[impl] engineering parameters (not clinical thresholds); see ADR-0013."""
    min_valid_fraction: float = 0.5      # a 10-min window / 1-min segment needs this much usable signal
    baseline_quiet_quantile: float = 0.5  # keep the 1-min segments with bandwidth <= this quantile ("less oscillatory")
    baseline_iterations: int = 5
    # initial baseline estimate = median of this longer window (FIGO 4.1.1 allows "evaluation of longer time
    # periods"); stops a > 5-min deceleration from becoming the baseline
    baseline_context_min: int = 30
    uc_smooth_s: float = 10.0            # moving average of the UC signal
    uc_tone_window_s: float = 600.0      # resting tone = rolling 20th percentile over this window
    uc_tone_quantile: float = 0.2
    uc_min_peak_units: float = 10.0      # a contraction peak must have at least this prominence (UC units)
    uc_width_rel_height: float = 0.85    # contraction duration measured at 85 % of the prominence (near the base)
    event_smooth_s: float = 5.0          # moving median before timing events
    event_return_bpm: float = 5.0        # an event ends when the FHR is back within this distance of the baseline
    association_after_s: float = 60.0    # a deceleration belongs to a contraction it overlaps (contraction +60 s)
    min_contractions_for_repetitive: int = 3


DEFAULT_CONFIG = AnalysisConfig()
NADIR_FRACTION = 0.9   # [impl] see detect_events


@dataclass
class Event:
    kind: str                 # "acceleration" | "deceleration"
    start_s: float
    end_s: float
    peak_s: float             # peak (acceleration) or nadir (deceleration)
    amplitude_bpm: float      # |peak - baseline|
    shape: str = ""           # decelerations: "variable" (V-shaped) | "late" (gradual / reduced variability)
    prolonged: bool = False
    touches_gap: bool = False

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class FigoResult:
    baseline_bpm: float | None                 # median of the 10-min window baselines
    baseline_per_min: np.ndarray               # bpm, NaN where not estimable
    variability_per_min: np.ndarray            # 10-min mean of 1-min bandwidths in baseline segments
    variability_bpm: float | None              # median over the trace
    accelerations: list[Event]
    decelerations: list[Event]
    contractions: list[tuple[float, float]]    # (start_s, end_s)
    features: dict = field(default_factory=dict)
    category: str | None = None                # "normal" | "suspicious" | "pathological" | None (not assessable)
    reasons: list[str] = field(default_factory=list)
    not_assessed: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- helpers
def _bandwidth_per_segment(x: np.ndarray, fs: float, seg_s: float, usable: np.ndarray,
                           min_frac: float) -> np.ndarray:
    n = int(round(seg_s * fs))
    k = x.size // n
    out = np.full(k, np.nan)
    for i in range(k):
        s = slice(i * n, (i + 1) * n)
        v = x[s][usable[s]]
        if v.size >= min_frac * n:
            out[i] = v.max() - v.min()
    return out


def _excursion_runs(d: np.ndarray, sign: int, margin: float = 0.0) -> list[tuple[int, int]]:
    """Runs where the excursion from baseline has the given sign (finite samples only)."""
    m = np.isfinite(d) & (sign * d > margin)
    return _runs(m)


def _smooth(x: np.ndarray, fs: float, seconds: float) -> np.ndarray:
    """Centred moving median that ignores NaNs and keeps NaN where the input is NaN."""
    k = int(round(seconds * fs))
    if k <= 1:
        return x
    import pandas as pd

    sm = pd.Series(x).rolling(k, center=True, min_periods=1).median().to_numpy(dtype=float, copy=True)
    sm[~np.isfinite(x)] = np.nan
    return sm


def detect_events(x: np.ndarray, base: np.ndarray, fs: float, ga_weeks: float | None = None,
                  low_amplitude_late: bool = False,
                  cfg: AnalysisConfig | None = None) -> tuple[list[Event], list[Event]]:
    """Accelerations and decelerations relative to a per-sample baseline.

    [impl] Events are timed on the FHR smoothed with a centred `event_smooth_s` moving median (removes beat-to-beat
    jitter; FIGO assesses the shape of the change, not single beats). An event spans the samples where the smoothed
    FHR is more than `event_return_bpm` away from the baseline (it ends when the FHR is back within that distance,
    so consecutive decelerations that do not quite reach the baseline are not merged into one long event); its
    amplitude is the largest smoothed excursion inside it.
    """
    cfg = cfg or DEFAULT_CONFIG
    d = _smooth(x, fs, cfg.event_smooth_s) - base
    gap = ~np.isfinite(x)
    acc_amp, acc_dur = ACCEL_AMPLITUDE_BPM, ACCEL_MIN_DURATION_S
    if ga_weeks is not None and ga_weeks < PRETERM_ACCEL_GA_WEEKS:
        acc_amp, acc_dur = PRETERM_ACCEL_AMPLITUDE_BPM, PRETERM_ACCEL_MIN_DURATION_S

    def touches(a: int, b: int) -> bool:
        return bool((a > 0 and gap[a - 1]) or (b < x.size and gap[b]))

    accs: list[Event] = []
    for a, b in _excursion_runs(d, +1, cfg.event_return_bpm):
        dur = (b - a) / fs
        p = a + int(np.nanargmax(d[a:b]))
        amp = d[p]
        if amp > acc_amp and acc_dur < dur < ACCEL_MAX_DURATION_S and (p - a) / fs < ACCEL_MAX_ONSET_TO_PEAK_S:
            accs.append(Event("acceleration", a / fs, b / fs, p / fs, float(amp), touches_gap=touches(a, b)))

    decs: list[Event] = []
    for a, b in _excursion_runs(d, -1, cfg.event_return_bpm):
        dur = (b - a) / fs
        p = a + int(np.nanargmin(d[a:b]))
        amp = -d[p]
        if dur <= DECEL_MIN_DURATION_S:
            continue
        # [impl] onset/recovery are timed to the first/last sample at >= 90 % of the depth, so a flat-bottomed
        # deceleration with beat-to-beat noise is not called gradual because of where the noise puts the minimum
        deep = np.flatnonzero(np.nan_to_num(-d[a:b], nan=0.0) >= NADIR_FRACTION * amp)
        onset, recovery = deep[0] / fs, (b - a - 1 - deep[-1]) / fs
        gradual = onset > GRADUAL_S or recovery > GRADUAL_S
        if amp > DECEL_AMPLITUDE_BPM or (low_amplitude_late and gradual and amp >= LATE_LOW_AMPLITUDE_BPM):
            decs.append(Event("deceleration", a / fs, b / fs, p / fs, float(amp),
                              shape="late" if gradual else "variable",
                              prolonged=dur > PROLONGED_DECEL_S, touches_gap=touches(a, b)))
    return accs, decs


def _event_mask(n: int, fs: float, events: list[Event]) -> np.ndarray:
    m = np.zeros(n, dtype=bool)
    for e in events:
        m[int(e.start_s * fs):int(np.ceil(e.end_s * fs))] = True
    return m


def estimate_baseline(x: np.ndarray, fs: float, cfg: AnalysisConfig = DEFAULT_CONFIG,
                      ga_weeks: float | None = None) -> np.ndarray:
    """Per-minute baseline: the FIGO baseline of the 10-min window centred on each minute.

    FIGO 4.1.1: "the mean level of the most horizontal and less oscillatory FHR segments ... estimated in time
    periods of 10 minutes". [impl] Per window: start from the median of the surrounding 30 min; repeat: remove
    accelerations and decelerations (FIGO definitions, relative to the current estimate), split the rest into
    1-min segments, keep the less oscillatory half (bandwidth <= median bandwidth) and take the mean of those
    samples. Not rounded (FIGO does not round).
    """
    seg = int(VARIABILITY_SEGMENT_S * fs)
    n_min = x.size // seg
    half = BASELINE_WINDOW_MIN // 2
    out = np.full(n_min, np.nan)
    finite = np.isfinite(x)
    for m in range(n_min):
        lo = max(0, m - half + 1) * seg
        hi = min(n_min, m + half + 1) * seg
        w = x[lo:hi]
        fw = finite[lo:hi]
        if fw.sum() < cfg.min_valid_fraction * BASELINE_WINDOW_MIN * seg:
            continue
        c = cfg.baseline_context_min // 2
        ctx = x[max(0, m - c + 1) * seg:min(n_min, m + c + 1) * seg]
        b = float(np.median(ctx[np.isfinite(ctx)]))
        for _ in range(cfg.baseline_iterations):
            accs, decs = detect_events(w, np.full(w.size, b), fs, ga_weeks, cfg=cfg)
            keep = fw & ~_event_mask(w.size, fs, accs + decs)
            bw = _bandwidth_per_segment(w, fs, VARIABILITY_SEGMENT_S, keep, cfg.min_valid_fraction)
            ok = np.isfinite(bw)
            if not ok.any():
                break
            quiet = np.flatnonzero(ok & (bw <= np.nanquantile(bw, cfg.baseline_quiet_quantile)))
            sel = np.zeros(w.size, dtype=bool)
            for i in quiet:
                sel[i * seg:(i + 1) * seg] = True
            sel &= keep
            new = float(np.mean(w[sel]))
            if abs(new - b) < 0.1:
                b = new
                break
            b = new
        out[m] = b
    return out


def detect_contractions(uc: np.ndarray, fs: float, cfg: AnalysisConfig = DEFAULT_CONFIG) -> list[tuple[float, float]]:
    """Contractions in a uterine activity signal (0 / NaN = missing).

    FIGO 4.1.8: bell-shaped rises "with 45-120 seconds in total duration". [impl] 10-s moving average, resting tone
    = rolling 20th percentile over 10 min; a contraction is a peak of the excursion above tone with prominence
    >= 10 units whose width near the base (85 % of the prominence) is 45-120 s (FIGO), so neighbouring contractions
    separate at the trough between them. FIGO notes that with a tocodynamometer "only the frequency
    of contractions can be reliably evaluated", which is all this is used for.
    """
    u = np.asarray(uc, dtype=float).copy()
    u[~np.isfinite(u) | (u <= 0)] = np.nan
    if np.isfinite(u).sum() == 0:
        return []
    k = max(1, int(cfg.uc_smooth_s * fs))
    valid = np.isfinite(u)
    num = np.convolve(np.where(valid, u, 0.0), np.ones(k), "same")
    den = np.convolve(valid.astype(float), np.ones(k), "same")
    s = np.where(den >= k / 2, num / np.maximum(den, 1), np.nan)
    # rolling tone on a 1-s grid for speed
    step = max(1, int(fs))
    grid = s[::step]
    wt = max(1, int(cfg.uc_tone_window_s))
    tone_g = np.full(grid.size, np.nan)
    for i in range(grid.size):
        seg = grid[max(0, i - wt // 2):i + wt // 2 + 1]
        seg = seg[np.isfinite(seg)]
        if seg.size >= 0.25 * wt:
            tone_g[i] = np.quantile(seg, cfg.uc_tone_quantile)
    tone = np.repeat(tone_g, step)[:s.size]
    e = s - tone
    from scipy.signal import find_peaks

    filled = np.where(np.isfinite(e), e, 0.0)
    peaks, props = find_peaks(filled, prominence=cfg.uc_min_peak_units, rel_height=cfg.uc_width_rel_height,
                              width=(CONTRACTION_DURATION_S[0] * fs, CONTRACTION_DURATION_S[1] * fs))
    out = []
    for lo, hi in zip(props["left_ips"], props["right_ips"], strict=True):
        if np.isfinite(e[int(lo):int(np.ceil(hi)) + 1]).mean() >= 0.8:   # contraction must be mostly recorded
            out.append((float(lo) / fs, float(hi) / fs))
    return out


def _longest_run_min(flags: np.ndarray) -> int:
    runs = _runs(flags)
    return max((b - a for a, b in runs), default=0)


def _associated(decel: Event, contractions: list[tuple[float, float]], after_s: float) -> list[int]:
    return [i for i, (a, b) in enumerate(contractions) if decel.start_s < b + after_s and decel.end_s > a]


# ---------------------------------------------------------------- main entry point
def analyse(trace: CleanTrace, uc: np.ndarray | None = None, ga_weeks: float | None = None,
            cfg: AnalysisConfig = DEFAULT_CONFIG) -> FigoResult:
    x, fs = trace.fhr, trace.fs
    seg = int(VARIABILITY_SEGMENT_S * fs)
    base_min = estimate_baseline(x, fs, cfg, ga_weeks)
    n_min = base_min.size
    not_assessed = ["sinusoidal pattern (not implemented)",
                    "early decelerations (not separated from late-type; FIGO gives no numbers for 'shallow, short')"]
    if n_min == 0 or not np.isfinite(base_min).any():
        return FigoResult(None, base_min, np.full(n_min, np.nan), None, [], [], [], {},
                          None, ["not enough usable signal to estimate a baseline"], not_assessed)

    # per-sample baseline (minute values, gaps filled from neighbours for event detection only)
    idx = np.arange(n_min)
    ok = np.isfinite(base_min)
    base_filled = np.interp(idx, idx[ok], base_min[ok])
    base = np.repeat(base_filled, seg)
    base = np.concatenate([base, np.full(x.size - base.size, base_filled[-1])])

    accs, decs = detect_events(x, base, fs, ga_weeks, cfg=cfg)

    # variability: 1-min bandwidths in baseline segments (no events, no interpolated samples), averaged over 10 min
    interp = trace.interpolated if trace.interpolated is not None else np.zeros(x.size, dtype=bool)
    usable = np.isfinite(x) & ~interp
    in_event = _event_mask(x.size, fs, accs + decs)
    bw_base = _bandwidth_per_segment(x, fs, VARIABILITY_SEGMENT_S, usable & ~in_event, cfg.min_valid_fraction)
    half = BASELINE_WINDOW_MIN // 2
    var_min = np.full(n_min, np.nan)
    for m in range(n_min):
        w = bw_base[max(0, m - half + 1):m + half + 1]
        if np.isfinite(w).sum() >= 3:
            var_min[m] = float(np.nanmean(w))

    reduced_base = _longest_run_min(np.isfinite(var_min) & (var_min < NORMAL_VARIABILITY_BPM[0]))
    increased = _longest_run_min(np.isfinite(var_min) & (var_min > NORMAL_VARIABILITY_BPM[1]))
    bw_all = _bandwidth_per_segment(x, fs, VARIABILITY_SEGMENT_S, usable, cfg.min_valid_fraction)
    reduced_in_decel = False
    for e in decs:
        if e.duration_s > REDUCED_VAR_DECEL_MIN * 60:
            a, b = int(np.ceil(e.start_s / 60)), int(e.end_s // 60)
            w = bw_all[a:b]
            if np.isfinite(w).any() and np.nanmean(w) < NORMAL_VARIABILITY_BPM[0]:
                reduced_in_decel = True
                e.shape = "late"   # FIGO late: "and/or reduced variability within the deceleration"
    reduced_var = reduced_base > REDUCED_VAR_BASELINE_MIN or reduced_in_decel
    increased_var = increased > INCREASED_VAR_MIN

    # FIGO: with no accelerations and reduced variability, late decelerations include 10-15 bpm amplitude
    if not accs and reduced_var:
        _, decs = detect_events(x, base, fs, ga_weeks, low_amplitude_late=True, cfg=cfg)

    tachy = _longest_run_min(np.isfinite(base_min) & (base_min > NORMAL_BASELINE_BPM[1]))
    brady = _longest_run_min(np.isfinite(base_min) & (base_min < NORMAL_BASELINE_BPM[0]))
    severe_brady = _longest_run_min(np.isfinite(base_min) & (base_min < PATHOLOGICAL_BASELINE_BPM))
    tachycardia = tachy > BRADY_TACHY_MIN_DURATION_MIN
    bradycardia = brady > BRADY_TACHY_MIN_DURATION_MIN
    baseline_below_100 = severe_brady > BRADY_TACHY_MIN_DURATION_MIN

    contractions = detect_contractions(uc, fs, cfg) if uc is not None else []
    uc_usable = uc is not None and np.mean(np.isfinite(uc) & (np.asarray(uc) > 0)) >= cfg.min_valid_fraction
    dur_min = x.size / fs / 60

    # repetitive decelerations (any type) and repetitive late/prolonged decelerations, in sliding windows
    def repetitive(window_min: int, only_late_or_prolonged: bool) -> bool:
        if not contractions:
            return False
        for start in np.arange(0, max(dur_min - window_min, 0) + 1e-9, 1.0):
            a, b = start * 60, (start + window_min) * 60
            cs = [i for i, (ca, cb) in enumerate(contractions) if ca >= a and cb <= b]
            if len(cs) < cfg.min_contractions_for_repetitive:
                continue
            hit = set()
            for e in decs:
                if only_late_or_prolonged and not (e.shape == "late" or e.prolonged):
                    continue
                hit.update(i for i in _associated(e, contractions, cfg.association_after_s) if i in cs)
            if len(hit) > REPETITIVE_FRACTION * len(cs):
                return True
        return False

    rep_window = REPETITIVE_WINDOW_REDUCED_VAR_MIN if reduced_var else REPETITIVE_WINDOW_MIN
    rep_any = repetitive(BASELINE_WINDOW_MIN * 3, False) if uc_usable else None
    rep_late = repetitive(rep_window, True) if uc_usable else None
    long_prolonged = any(e.duration_s > PATHOLOGICAL_PROLONGED_S for e in decs)

    per10 = [sum(1 for a, _ in contractions if s * 60 <= a < (s + 10) * 60) for s in range(0, int(dur_min) - 9, 10)]
    features = {
        "duration_min": round(dur_min, 1),
        "baseline_bpm": round(float(np.nanmedian(base_min)), 1),
        "tachycardia_longest_min": tachy, "bradycardia_longest_min": brady,
        "variability_bpm": round(float(np.nanmedian(var_min)), 1) if np.isfinite(var_min).any() else None,
        "reduced_variability_longest_min": reduced_base, "increased_variability_longest_min": increased,
        "reduced_variability_in_decel": reduced_in_decel,
        "accelerations": len(accs), "decelerations": len(decs),
        "decel_variable": sum(e.shape == "variable" for e in decs),
        "decel_late_type": sum(e.shape == "late" for e in decs),
        "decel_prolonged": sum(e.prolonged for e in decs),
        "decel_over_5min": sum(e.duration_s > PATHOLOGICAL_PROLONGED_S for e in decs),
        "decel_total_area_bpm_min": round(sum(e.amplitude_bpm * e.duration_s / 60 for e in decs), 1),
        "contractions": len(contractions),
        "contractions_per_10min": round(len(contractions) / dur_min * 10, 2) if dur_min else None,
        "tachysystole": bool(any(a > TACHYSYSTOLE_PER_10MIN and b > TACHYSYSTOLE_PER_10MIN
                                 for a, b in zip(per10, per10[1:], strict=False))),
        "uc_usable": bool(uc_usable),
        "repetitive_decelerations": rep_any, "repetitive_late_or_prolonged": rep_late,
        "signal_loss_pct": round(trace.missing_pct, 1), "usable_pct": round(trace.usable_pct, 1),
    }

    category, reasons = classify(
        baseline_ok=not (tachycardia or bradycardia), baseline_below_100=baseline_below_100,
        reduced_var=reduced_var, increased_var=increased_var,
        repetitive_any=rep_any, repetitive_late_or_prolonged=rep_late, prolonged_over_5min=long_prolonged,
        decelerations_present=bool(decs), tachycardia=tachycardia, bradycardia=bradycardia)
    if rep_any is None:
        not_assessed.append("repetitive decelerations (no usable contraction signal)")
    return FigoResult(float(np.nanmedian(base_min)), base_min, var_min, features["variability_bpm"],
                      accs, decs, contractions, features, category, reasons, not_assessed)


def classify(*, baseline_ok: bool, baseline_below_100: bool, reduced_var: bool, increased_var: bool,
             repetitive_any: bool | None, repetitive_late_or_prolonged: bool | None, prolonged_over_5min: bool,
             decelerations_present: bool, tachycardia: bool = False,
             bradycardia: bool = False) -> tuple[str | None, list[str]]:
    """FIGO Table 1 (p.22). Pathological if any pathological feature; normal only if every normality criterion is
    met and assessed; suspicious otherwise. `None` (not assessable) when decelerations are present but their
    repetitiveness cannot be assessed and no other feature decides the class."""
    path: list[str] = []
    if baseline_below_100:
        path.append("baseline < 100 bpm for more than 10 min (FIGO Table 1)")
    if reduced_var:
        path.append("reduced variability (FIGO 4.1.2, Table 1)")
    if increased_var:
        path.append("increased variability / saltatory pattern (FIGO 4.1.2, Table 1)")
    if repetitive_late_or_prolonged:
        path.append("repetitive late or prolonged decelerations (FIGO Table 1)")
    if prolonged_over_5min:
        path.append("prolonged deceleration lasting more than 5 min (FIGO Table 1)")
    sus: list[str] = []
    if not baseline_ok:
        if tachycardia:
            sus.append("tachycardia: baseline > 160 bpm for more than 10 min (FIGO 4.1.1)")
        if bradycardia and not baseline_below_100:
            sus.append("bradycardia: baseline < 110 bpm for more than 10 min (FIGO 4.1.1)")
    if repetitive_any and not repetitive_late_or_prolonged:
        sus.append("repetitive decelerations (FIGO Table 1)")
    # the category is decided by the worst feature, but every abnormal finding is reported so the doctor sees all
    if path:
        return "pathological", path + sus
    if sus:
        return "suspicious", sus
    if decelerations_present and repetitive_any is None:
        return None, ["decelerations present but no usable contraction signal to judge if they are repetitive"]
    return "normal", ["baseline 110-160 bpm, variability 5-25 bpm, no repetitive decelerations (FIGO Table 1)"]
