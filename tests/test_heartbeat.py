"""M2 heartbeat estimators (M01-M10): synthetic signals with a known rate; no raw data needed (runs in CI)."""
import numpy as np
import pytest

from ml.heartbeat import (
    DEFAULT,
    fhr_from_abdominal,
    fhr_from_pcg,
    periodicity_bpm,
    reference_rates,
    score,
)

RNG = np.random.default_rng(0)


def spikes(n: int, fs: float, bpm: float, width_s: float = 0.02, phase_s: float = 0.0) -> np.ndarray:
    t = np.arange(n) / fs
    x = np.zeros(n)
    for b in np.arange(phase_s, n / fs, 60.0 / bpm):
        x += np.exp(-0.5 * ((t - b) / (width_s / 2)) ** 2)
    return x


def test_m01_periodicity_of_a_pulse_train():
    env = spikes(1000, 100.0, 140.0, width_s=0.05)
    bpm, q = periodicity_bpm(env, 100.0, DEFAULT.search_bpm)
    assert bpm == pytest.approx(140.0, abs=1.0) and q > 0.5


def test_m02_flat_signal_has_no_rate():
    assert periodicity_bpm(np.ones(1000), 100.0, DEFAULT.search_bpm) == (None, 0.0)


@pytest.mark.parametrize("fhr", [115.0, 140.0, 165.0])
def test_m03_abdominal_mixture_gives_fetal_not_maternal_rate(fhr):
    fs, n = 500.0, 500 * 60
    maternal = 10 * spikes(n, fs, 80.0, width_s=0.06, phase_s=0.13)
    fetal = 1.0 * spikes(n, fs, fhr, width_s=0.02, phase_s=0.05)
    x = np.stack([maternal * g + fetal + 0.05 * RNG.standard_normal(n) for g in (1.0, 0.7, 1.3, 0.9)], axis=1)
    est = fhr_from_abdominal(x, fs)
    rates = [w.bpm for w in est.windows if w.bpm is not None]
    assert est.coverage >= 0.8
    assert np.median(rates) == pytest.approx(fhr, abs=2.0)
    assert len(est.maternal_peaks) == pytest.approx(80, abs=3)     # 80 bpm for 60 s


def test_m04_pcg_bursts():
    fs, n, bpm = 2000.0, 2000 * 40, 150.0
    t = np.arange(n) / fs
    tone = np.sin(2 * np.pi * 150 * t)
    x = tone * spikes(n, fs, bpm, width_s=0.04) + 0.05 * RNG.standard_normal(n)
    est = fhr_from_pcg(x, fs)
    assert np.median([w.bpm for w in est.windows if w.bpm]) == pytest.approx(bpm, abs=2.0)


def test_m05_noise_mostly_rejected_by_quality():
    fs = 2000.0
    est = fhr_from_pcg(RNG.standard_normal(int(fs * 60)), fs)
    assert est.coverage <= 0.5


def test_m06_input_checks():
    with pytest.raises(ValueError):
        fhr_from_pcg(np.zeros((1000, 2)), 2000.0)
    with pytest.raises(ValueError):
        fhr_from_pcg(np.zeros(100), 2000.0)
    with pytest.raises(ValueError):
        fhr_from_abdominal(np.zeros((100, 4)), 500.0)


def test_m07_reference_rates_regular_and_gap():
    beats = np.arange(0, 30, 0.5)                        # 120 bpm for 30 s
    beats = beats[(beats < 12) | (beats > 19.5)]         # a 7.5-s hole in window 1
    ref = reference_rates(beats, 3)
    assert ref[0] == pytest.approx(120.0) and ref[1] is None and ref[2] == pytest.approx(120.0)


def test_m08_reference_rates_flags_and_implausible_intervals():
    beats = np.arange(0, 10, 0.4)                        # 150 bpm
    valid = np.ones(beats.size, bool)
    valid[5:15] = False                                  # 4 s unverified -> span below 80 %
    assert reference_rates(beats, 1, valid=valid) == [None]
    doubled = np.sort(np.r_[beats, 5.01])                # a doubled annotation (10 ms interval)
    assert reference_rates(doubled, 1) == [None]


def test_m09_score_known_errors():
    s = score([140.0, 150.0, None, 130.0], [140.0, 140.0, 135.0, None])
    assert s["windows_with_reference"] == 3 and s["estimated"] == 2
    assert s["coverage"] == pytest.approx(2 / 3)
    assert s["mae_bpm"] == pytest.approx(5.0) and s["within_5_bpm"] == pytest.approx(0.5)
    assert s["bias_bpm"] == pytest.approx(5.0)


def test_m10_config_is_engineering_not_clinical():
    """Search band covers FIGO bradycardia (< 110) and tachycardia (> 160) so they are not clipped."""
    lo, hi = DEFAULT.search_bpm
    assert lo < 110 and hi > 160
    assert DEFAULT.window_s == 10.0                      # matches the SUFHSDB 10-s CTG reference
