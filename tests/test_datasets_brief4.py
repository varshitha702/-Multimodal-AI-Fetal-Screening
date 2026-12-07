"""Brief-4 dataset helpers (D01-D08): CTU-UHB header parsing, signal loss, PhysioNet checksum list,
Maternal Health Risk duplicate report. Synthetic inputs with known answers; no raw data needed."""
import numpy as np
import pandas as pd
import pytest

from ml.ctu_uhb import parse_header_fields, signal_loss_fraction
from ml.maternal_risk import FEATURES, duplicate_report
from scripts.download_physionet import parse_sums

HEADER = """1001 2 4 19200
1001.dat 16 100(0)/bpm 12 0 15050 20101 0 FHR
#-- Outcome measures
#pH           7.14
#BDecf        8.14
#BE           -10.5
#Apgar1       6
#Apgar5       8
#Gest. weeks  37
#Rec. type    12
#Pos. II.st.  14400
#pCO2         NaN
"""


def test_d01_header_outcomes_parsed():
    f = parse_header_fields(HEADER)
    assert f["pH"] == 7.14 and f["BDecf"] == 8.14 and f["BE"] == -10.5


def test_d02_header_keys_with_digits_and_punctuation():
    # Apgar1/Apgar5 were silently dropped by an earlier regex; keep them.
    f = parse_header_fields(HEADER)
    assert f["Apgar1"] == 6 and f["Apgar5"] == 8
    assert f["Gest. weeks"] == 37 and f["Rec. type"] == 12 and f["Pos. II.st."] == 14400


def test_d03_header_nan_and_signal_lines():
    f = parse_header_fields(HEADER)
    assert np.isnan(f["pCO2"])
    assert not any(k.startswith("1001") for k in f)


def test_d04_signal_loss_fraction():
    assert signal_loss_fraction(np.array([120, 0, 130, 0])) == 0.5
    assert signal_loss_fraction(np.array([120.0, np.nan, 130.0, 140.0])) == 0.25
    assert signal_loss_fraction(np.array([])) == 1.0
    assert signal_loss_fraction(np.full(10, 140.0)) == 0.0


def test_d05_parse_sums_ok():
    text = "abc123  1001.hea\nDEF456 *sub/1001.dat\n\n"
    assert parse_sums(text) == [("abc123", "1001.hea"), ("def456", "sub/1001.dat")]


@pytest.mark.parametrize("bad", ["abc  ../evil.py", "abc  /etc/passwd"])
def test_d06_parse_sums_rejects_unsafe_paths(bad):
    with pytest.raises(ValueError):
        parse_sums(bad)


def _maternal(rows):
    return pd.DataFrame(rows, columns=FEATURES + ["RiskLevel"])


def test_d07_duplicate_report_counts():
    a = [25, 120, 80, 7.0, 98.0, 70, "low risk"]
    b = [35, 140, 90, 15.0, 98.0, 80, "high risk"]
    rep = duplicate_report(_maternal([a, a, a, b]))
    assert rep["rows"] == 4 and rep["unique_rows"] == 2
    assert rep["extra_copies"] == 2 and rep["rows_in_duplicate_groups"] == 3
    assert rep["class_counts_unique_rows"] == {"low risk": 1, "mid risk": 0, "high risk": 1}


def test_d08_duplicate_report_conflicting_labels():
    a = [25, 120, 80, 7.0, 98.0, 70, "low risk"]
    a_mid = a[:-1] + ["mid risk"]
    rep = duplicate_report(_maternal([a, a_mid]))
    assert rep["unique_rows"] == 2 and rep["extra_copies"] == 0
    assert rep["unique_feature_vectors"] == 1 and rep["feature_vectors_with_conflicting_labels"] == 1


def test_d09_sufhsdb_ctg_cell_keeps_unreported_windows():
    from ml.heartbeat_data import parse_ctg_cell
    assert parse_ctg_cell("[]-142-130-135") == [None, 142.0, 130.0, 135.0]
    assert parse_ctg_cell("132-148-150-150") == [132.0, 148.0, 150.0, 150.0]
    assert parse_ctg_cell(float("nan")) == [] and parse_ctg_cell(None) == []
    assert parse_ctg_cell(140) == [140.0]
    with pytest.raises(ValueError):
        parse_ctg_cell("140-abc")


@pytest.mark.parametrize("sid,name", [("F93001", "f1"), ("F93017", "f17"), ("F93102", "f102"),
                                      ("17-1: right twin", "f17-1"), ("F31-2:left twin", "f31-2"),
                                      ("F102: right twin", "f102"), ("105-1:left twin", "f105-1")])
def test_d10_sufhsdb_subject_to_record(sid, name):
    from ml.heartbeat_data import sufhsdb_record_name
    assert sufhsdb_record_name(sid) == name


def test_d11_instantaneous_bpm():
    from ml.heartbeat_data import instantaneous_bpm
    # beats every 0.5 s at 1 kHz -> 120 bpm
    np.testing.assert_allclose(instantaneous_bpm(np.array([0, 500, 1000, 1500]), 1000.0), [120.0] * 3)


@pytest.mark.parametrize("name,snr", [("fetalPCG_simulatedSNR-10_2dB", -10.2), ("fetalPCG_simulatedSNR-20dB", -20.0),
                                      ("fetalPCG_simulatedSNR-4_4dB", -4.4)])
def test_d12_simfpcg_snr_from_name(name, snr):
    from ml.heartbeat_data import snr_from_name
    assert snr_from_name(name) == snr
