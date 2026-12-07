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
