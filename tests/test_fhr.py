"""M1a raw FHR trace handling (A01-...): loading and artefact handling on synthetic traces with known answers.
FIGO 2015 feature tests are added with the FIGO rules."""
import numpy as np
import pytest

from ml.fhr import ArtefactConfig, clean_fhr, load_fhr

FS = 4.0


def flat(bpm=140.0, minutes=10.0):
    return np.full(int(minutes * 60 * FS), bpm)


def test_a01_clean_trace_untouched():
    t = clean_fhr(flat())
    assert t.missing_pct == 0 and t.artefact_pct == 0 and t.interpolated_pct == 0 and t.usable_pct == 100
    np.testing.assert_array_equal(t.fhr, flat())


def test_a02_zeros_and_nan_are_signal_loss():
    x = flat()
    x[:240] = 0          # 1 min of zeros at the start (cannot be interpolated: no left neighbour)
    x[1000:1240] = np.nan
    t = clean_fhr(x)
    assert t.missing_pct == pytest.approx(100 * 480 / x.size)
    assert t.usable_pct == pytest.approx(100 - t.missing_pct)


def test_a03_short_gap_interpolated_long_gap_kept():
    x = flat()
    x[100:110] = 0       # 2.5 s gap -> filled
    x[500:600] = 0       # 25 s gap -> stays missing
    t = clean_fhr(x)
    assert np.all(t.fhr[100:110] == 140) and np.all(np.isnan(t.fhr[500:600]))
    assert t.interpolated_pct == pytest.approx(100 * 10 / x.size)
    assert t.interpolated[100:110].all() and t.interpolated.sum() == 10


def test_a04_out_of_range_removed():
    x = flat()
    x[50] = 30
    x[60] = 280
    t = clean_fhr(x)
    assert t.artefact_pct == pytest.approx(100 * 2 / x.size)
    assert t.fhr[50] == 140 and t.fhr[60] == 140  # isolated samples interpolated back


def test_a05_spike_removed_but_real_step_kept():
    x = flat()
    x[200] = 200                       # single 60-bpm spike: artefact
    x[1200:] = 150                     # 10-bpm step: physiological, kept
    t = clean_fhr(x)
    assert t.fhr[200] == 140
    assert np.all(t.fhr[1300:] == 150)
    assert t.artefact_pct == pytest.approx(100 / x.size)


def test_a06_config_is_respected():
    x = flat()
    x[50] = 45
    assert clean_fhr(x, cfg=ArtefactConfig(valid_bpm=(40.0, 240.0), spike_bpm=200)).artefact_pct == 0


@pytest.mark.parametrize("bad", [np.array([]), np.ones((3, 3))])
def test_a07_invalid_input(bad):
    with pytest.raises(ValueError):
        clean_fhr(bad)


def test_a08_csv_single_column_and_time_column(tmp_path):
    p1 = tmp_path / "a.csv"
    p1.write_text("fhr\n140\n141\n0\n142\n")
    fhr, fs = load_fhr(p1)
    assert fs == 4.0 and fhr.tolist() == [140, 141, 0, 142]
    p2 = tmp_path / "b.csv"
    p2.write_text("time_s,fhr\n0,140\n0.5,141\n1.0,142\n")
    fhr, fs = load_fhr(p2)
    assert fs == 2.0 and fhr.tolist() == [140, 141, 142]


@pytest.mark.parametrize("text", ["", "fhr\n", "time_s,fhr\n0,140\n0,141\n", "a,b,c\n1,2,3\n"])
def test_a09_csv_invalid(tmp_path, text):
    p = tmp_path / "bad.csv"
    p.write_text(text)
    with pytest.raises(ValueError):
        load_fhr(p)


def test_a10_unsupported_extension(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("140\n")
    with pytest.raises(ValueError):
        load_fhr(p)


def test_a11_fast_real_drop_is_kept():
    # 40-bpm drop within one sample that stays down for 60 s (like an abrupt deceleration): must be kept
    x = flat()
    x[800:1040] = 100
    t = clean_fhr(x)
    assert t.artefact_pct == 0
    assert np.all(t.fhr[800:1040] == 100)


def test_a12_level_after_long_gap_accepted():
    x = flat()
    x[400:600] = 0          # 50 s gap
    x[600:] = 175           # new level after the gap (no reference): accepted
    t = clean_fhr(x)
    assert t.artefact_pct == 0 and np.all(t.fhr[600:] == 175)


def test_a13_unsettled_burst_rejected():
    x = flat()
    x[300:320] = np.tile([190.0, 100.0], 10)   # alternating 190/100: both > 25 bpm off, never settles
    t = clean_fhr(x)
    assert t.artefact_pct == pytest.approx(100 * 20 / x.size)
    assert np.all(t.fhr[300:320] == 140)


# ---------------------------------------------------------------- FIGO 2015 features (A14-...)
from ml import figo  # noqa: E402
from ml.figo import analyse, classify, detect_contractions  # noqa: E402


def trace(minutes=40.0, bpm=140.0, bw=10.0, seed=0):
    """Synthetic FHR at 4 Hz with ~`bw` bpm bandwidth per minute (smooth random oscillation)."""
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 * FS)
    t = np.arange(n) / FS
    osc = np.sin(2 * np.pi * t / 6.0 + rng.uniform(0, 6)) * 0.5 + np.sin(2 * np.pi * t / 11.0) * 0.5
    return bpm + osc * bw / 2


def bump(x, start_s, rise_s, plateau_s, fall_s, amp):
    """Add a trapezoid (amp > 0 acceleration, amp < 0 deceleration)."""
    i = int(start_s * FS)
    shape = np.concatenate([np.linspace(0, 1, int(rise_s * FS), endpoint=False), np.ones(int(plateau_s * FS)),
                            np.linspace(1, 0, int(fall_s * FS))])
    x[i:i + shape.size] += amp * shape
    return x


def run(x, uc=None, ga=None):
    return analyse(clean_fhr(x, FS), uc=uc, ga_weeks=ga)


def test_a14_normal_trace_baseline_and_category():
    r = run(trace())
    assert abs(r.baseline_bpm - 140) < 1.5
    assert 5 <= r.variability_bpm <= 25
    assert not r.accelerations and not r.decelerations
    assert r.category == "normal"


@pytest.mark.parametrize("bpm,cat", [(158, "normal"), (165, "suspicious"), (112, "normal"), (105, "suspicious"),
                                     (95, "pathological")])
def test_a15_baseline_ranges(bpm, cat):
    # FIGO 4.1.1 normal 110-160, tachy > 160 / brady < 110 for > 10 min; Table 1 pathological < 100
    r = run(trace(minutes=30, bpm=bpm))
    assert abs(r.baseline_bpm - bpm) < 1.5
    assert r.category == cat


def test_a16_short_tachycardia_not_counted():
    x = trace(minutes=40)
    x[int(15 * 60 * FS):int(23 * 60 * FS)] += 25        # 165 bpm for 8 min (< 10 min)
    r = run(x)
    assert r.features["tachycardia_longest_min"] <= 10 and r.category != "suspicious" or \
        "tachycardia" not in " ".join(r.reasons)


@pytest.mark.parametrize("amp,plateau,rise,ga,expected", [
    (20, 20, 5, None, 1),     # 20 bpm x ~25 s, abrupt -> acceleration (FIGO 4.1.3)
    (8, 20, 5, None, 0),      # peak ~13 bpm incl. variability: not > 15 bpm (amplitude is measured on the signal)
    (20, 4, 3, None, 0),      # lasts ~10 s, not > 15 s
    (20, 20, 40, None, 0),    # onset to peak 40 s, not abrupt
    (12, 8, 2, 30, 1),        # < 32 weeks: 10 bpm / 10 s variant
])
def test_a17_accelerations(amp, plateau, rise, ga, expected):
    x = bump(trace(minutes=20), 600, rise, plateau, 5, amp)
    assert len(run(x, ga=ga).accelerations) == expected


@pytest.mark.parametrize("onset,plateau,shape,prolonged", [
    (10, 40, "variable", False),   # onset to nadir < 30 s
    (40, 20, "late", False),       # onset to nadir > 30 s (FIGO gradual)
    (10, 200, "variable", True),   # > 3 min -> prolonged (FIGO 4.1.4)
])
def test_a18_deceleration_shape_and_prolonged(onset, plateau, shape, prolonged):
    x = bump(trace(minutes=30), 900, onset, plateau, 10, -30)
    r = run(x)
    assert len(r.decelerations) == 1
    e = r.decelerations[0]
    assert e.shape == shape and e.prolonged == prolonged and 25 < e.amplitude_bpm < 40


def test_a19_small_dip_is_not_a_deceleration():
    x = bump(trace(minutes=20), 600, 5, 30, 5, -8)      # ~13 bpm incl. variability: not > 15 bpm
    assert not run(x).decelerations


def test_a20_prolonged_over_5_min_is_pathological():
    x = bump(trace(minutes=40), 900, 20, 300, 20, -40)  # > 5 min below baseline
    r = run(x)
    assert r.features["decel_over_5min"] == 1 and r.category == "pathological"


@pytest.mark.parametrize("minutes,bw,expect_reduced,expect_increased", [
    (70, 3, True, False),    # < 5 bpm for > 50 min (FIGO 4.1.2)
    (40, 3, False, False),   # < 5 bpm but only 40 min
    (45, 32, False, True),   # > 25 bpm for > 30 min
    (25, 32, False, False),  # > 25 bpm for 25 min only
])
def test_a21_variability(minutes, bw, expect_reduced, expect_increased):
    r = run(trace(minutes=minutes, bw=bw))
    assert (r.features["reduced_variability_longest_min"] > 50) == expect_reduced
    assert (r.features["increased_variability_longest_min"] > 30) == expect_increased
    if expect_reduced or expect_increased:
        assert r.category == "pathological"


def uc_trace(minutes, every_s=180.0, dur_s=70.0, amp=40.0, tone=15.0):
    n = int(minutes * 60 * FS)
    u = np.full(n, tone)
    for s in np.arange(60, minutes * 60 - dur_s, every_s):
        i, k = int(s * FS), int(dur_s * FS)
        u[i:i + k] += amp * np.sin(np.linspace(0, np.pi, k))
    return u


@pytest.mark.parametrize("dur,expect", [(70.0, True), (30.0, False), (200.0, False)])
def test_a22_contractions_duration_45_120_s(dur, expect):
    u = uc_trace(30, dur_s=dur)
    c = detect_contractions(u, FS)
    n_true = len(np.arange(60, 30 * 60 - dur, 180.0))
    assert (len(c) == n_true) if expect else (len(c) == 0)


def late_decels_with_contractions(minutes, shape_onset):
    x = trace(minutes=minutes)
    u = uc_trace(minutes)
    for s in np.arange(60, minutes * 60 - 70, 180.0)[:-1]:
        bump(x, s + 30, shape_onset, 20, 40 if shape_onset > 30 else 10, -25)
    return x, u


def test_a23_repetitive_late_decelerations_pathological():
    x, u = late_decels_with_contractions(45, shape_onset=40)
    r = run(x, uc=u)
    assert r.features["repetitive_late_or_prolonged"] is True and r.category == "pathological"


def test_a24_repetitive_variable_decelerations_suspicious():
    x, u = late_decels_with_contractions(45, shape_onset=8)
    r = run(x, uc=u)
    assert r.features["repetitive_decelerations"] is True
    assert r.features["repetitive_late_or_prolonged"] is False and r.category == "suspicious"


def test_a25_decelerations_without_uc_not_assessable():
    x, _ = late_decels_with_contractions(45, shape_onset=8)
    r = run(x)
    assert r.category is None and any("contraction" in s for s in r.not_assessed)


def test_a26_no_signal_not_assessable():
    r = run(np.zeros(int(20 * 60 * FS)))
    assert r.category is None and r.baseline_bpm is None


def test_a27_table1_classify_rules():
    kw = dict(baseline_ok=True, baseline_below_100=False, reduced_var=False, increased_var=False,
              repetitive_any=False, repetitive_late_or_prolonged=False, prolonged_over_5min=False,
              decelerations_present=False)
    assert classify(**kw)[0] == "normal"
    assert classify(**{**kw, "baseline_ok": False, "tachycardia": True})[0] == "suspicious"
    assert classify(**{**kw, "repetitive_any": True})[0] == "suspicious"
    for k in ("baseline_below_100", "reduced_var", "increased_var", "repetitive_late_or_prolonged",
              "prolonged_over_5min"):
        assert classify(**{**kw, k: True})[0] == "pathological"
    assert classify(**{**kw, "repetitive_any": None, "decelerations_present": True})[0] is None
    assert classify(**{**kw, "repetitive_any": None, "decelerations_present": False})[0] == "normal"


def test_a28_cited_constants():
    # the thresholds exactly as quoted from FIGO 2015 (see ml/figo.py docstrings)
    assert figo.NORMAL_BASELINE_BPM == (110, 160) and figo.PATHOLOGICAL_BASELINE_BPM == 100
    assert figo.BRADY_TACHY_MIN_DURATION_MIN == 10 and figo.BASELINE_WINDOW_MIN == 10
    assert figo.NORMAL_VARIABILITY_BPM == (5, 25) and figo.VARIABILITY_SEGMENT_S == 60
    assert (figo.REDUCED_VAR_BASELINE_MIN, figo.REDUCED_VAR_DECEL_MIN, figo.INCREASED_VAR_MIN) == (50, 3, 30)
    assert (figo.ACCEL_AMPLITUDE_BPM, figo.ACCEL_MIN_DURATION_S, figo.ACCEL_MAX_DURATION_S,
            figo.ACCEL_MAX_ONSET_TO_PEAK_S) == (15, 15, 600, 30)
    assert (figo.PRETERM_ACCEL_GA_WEEKS, figo.PRETERM_ACCEL_AMPLITUDE_BPM, figo.PRETERM_ACCEL_MIN_DURATION_S) == \
        (32, 10, 10)
    assert (figo.DECEL_AMPLITUDE_BPM, figo.DECEL_MIN_DURATION_S, figo.GRADUAL_S) == (15, 15, 30)
    assert (figo.PROLONGED_DECEL_S, figo.PATHOLOGICAL_PROLONGED_S, figo.LATE_LOW_AMPLITUDE_BPM) == (180, 300, 10)
    assert figo.CONTRACTION_DURATION_S == (45, 120) and figo.REPETITIVE_FRACTION == 0.5
    assert (figo.REPETITIVE_WINDOW_MIN, figo.REPETITIVE_WINDOW_REDUCED_VAR_MIN, figo.TACHYSYSTOLE_PER_10MIN) == \
        (30, 20, 5)


def test_a29_consecutive_decelerations_not_merged():
    # two 30-bpm decelerations whose FHR comes back to ~3 bpm below baseline (not crossing it) between them
    x = trace(minutes=30)
    bump(x, 900, 8, 30, 8, -30)
    x[int(946 * FS):int(966 * FS)] -= 3
    bump(x, 966, 8, 30, 8, -30)
    r = run(x)
    assert len(r.decelerations) == 2 and not any(e.prolonged for e in r.decelerations)


def test_a30_pathological_reasons_include_suspicious_findings():
    cat, reasons = classify(baseline_ok=False, tachycardia=True, baseline_below_100=False, reduced_var=False,
                            increased_var=False, repetitive_any=True, repetitive_late_or_prolonged=True,
                            prolonged_over_5min=False, decelerations_present=True)
    assert cat == "pathological"
    assert any("tachycardia" in r for r in reasons) and any("late or prolonged" in r for r in reasons)
