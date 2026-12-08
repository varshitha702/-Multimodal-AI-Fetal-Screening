"""Pregnancy alert engine (L01-L16): every rule A1-A10 (normal, boundary, negative), ordering, missing data and
parent text. Synthetic visits; no data needed."""
from datetime import date, timedelta

import pytest

from ml.alerts import (
    FHR_NORMAL_BPM,
    TREND_DROP_BPM,
    TREND_MAX_DAYS,
    ModuleData,
    VisitData,
    evaluate,
    evaluate_each_visit,
)
from ml.figo import NORMAL_BASELINE_BPM

D0 = date(2026, 6, 1)


def visit(days_after: int = 0, ga: int = 200, **results) -> VisitData:
    return VisitData(D0 + timedelta(days=days_after), ga, {k: ModuleData(**v) for k, v in results.items()})


def rules(ev) -> list[str]:
    return [a.rule for a in ev.alerts]


@pytest.mark.parametrize(("cat", "rule", "level"), [("pathological", "A1", "Urgent"), ("suspicious", "A2", "Review"),
                                                    ("not_assessable", "A3", "Re-scan")])
def test_l01_ctg_categories(cat, rule, level):
    ev = evaluate([visit(ctg={"figo_category": cat})])
    assert rules(ev) == [rule] and ev.level == level


def test_l02_normal_ctg_no_alert():
    ev = evaluate([visit(ctg={"figo_category": "normal", "fhr_baseline_bpm": 140})])
    assert ev.alerts == [] and ev.level is None


def test_l03_fhr_range_is_figo():
    assert FHR_NORMAL_BPM == NORMAL_BASELINE_BPM == (110.0, 160.0)


@pytest.mark.parametrize(("bpm", "fires"), [(109.9, True), (110.0, False), (160.0, False), (160.1, True)])
def test_l04_recording_fhr_boundaries(bpm, fires):
    ev = evaluate([visit(heartbeat={"fhr_bpm": bpm, "fhr_coverage": 0.9})])
    assert (rules(ev) == ["A4"]) is fires
    if fires:
        assert "confirm with a CTG" in ev.alerts[0].reason


def test_l05_low_coverage_recording_is_rescan_not_rate_alert():
    ev = evaluate([visit(heartbeat={"fhr_bpm": 90, "fhr_coverage": 0.3})])
    assert rules(ev) == ["A5"] and ev.level == "Re-scan"
    assert rules(evaluate([visit(heartbeat={"fhr_bpm": 140, "fhr_coverage": 0.5})])) == []


def test_l06_trend_fires_on_fast_drop_only():
    fast = [visit(0, 200, heartbeat={"fhr_bpm": 150, "fhr_coverage": 1}),
            visit(TREND_MAX_DAYS, 214, heartbeat={"fhr_bpm": 150 - TREND_DROP_BPM, "fhr_coverage": 1})]
    assert "A6" in rules(evaluate(fast))
    slow = [fast[0], visit(TREND_MAX_DAYS + 1, 215, heartbeat={"fhr_bpm": 130, "fhr_coverage": 1})]
    assert "A6" not in rules(evaluate(slow))
    small = [fast[0], visit(7, 207, heartbeat={"fhr_bpm": 150 - TREND_DROP_BPM + 1, "fhr_coverage": 1})]
    assert "A6" not in rules(evaluate(small))


def test_l07_trend_ignores_low_coverage_recordings():
    v = [visit(0, 200, heartbeat={"fhr_bpm": 150, "fhr_coverage": 1}),
         visit(7, 207, heartbeat={"fhr_bpm": 100, "fhr_coverage": 0.2})]
    assert "A6" not in rules(evaluate(v))


@pytest.mark.parametrize(("ctar", "fires"), [(0.339, False), (0.34, True)])
def test_l08_heart_size_ase_boundary(ctar, fires):
    ev = evaluate([visit(heart_us={"ctar": ctar, "heart_found": True, "low_reliability": False})])
    assert (rules(ev) == ["A7"]) is fires


def test_l09_unreliable_heart_is_rescan_not_size_alert():
    ev = evaluate([visit(heart_us={"ctar": 0.45, "heart_found": True, "low_reliability": True})])
    assert rules(ev) == ["A8"] and ev.level == "Re-scan"
    assert rules(evaluate([visit(heart_us={"heart_found": False})])) == ["A8"]


@pytest.mark.parametrize(("z", "fires"), [(-1.89, True), (-1.88, False), (1.88, False), (1.89, True)])
def test_l10_hc_centile_boundaries(z, fires):
    ev = evaluate([visit(head_us={"hc_z": z, "plane_ok": True, "low_reliability": False})])
    assert (rules(ev) == ["A9"]) is fires


def test_l11_head_plane_not_confirmed_is_rescan():
    assert rules(evaluate([visit(head_us={"hc_z": -3, "plane_ok": False})])) == ["A8"]


@pytest.mark.parametrize(("risk", "fires"), [("high risk", True), ("mid risk", False), ("low risk", False)])
def test_l12_maternal_high_risk_only(risk, fires):
    ev = evaluate([visit(maternal={"maternal_risk": risk})])
    assert (rules(ev) == ["A10"]) is fires


def test_l13_ordering_level_then_heart_first():
    ev = evaluate([visit(maternal={"maternal_risk": "high risk"}, head_us={"plane_ok": False},
                         heart_us={"ctar": 0.4, "heart_found": True, "low_reliability": False},
                         ctg={"figo_category": "pathological"})])
    assert rules(ev) == ["A1", "A7", "A10", "A8"] and ev.level == "Urgent"


def test_l14_missing_modules_listed_never_normal():
    ev = evaluate([visit(ctg={"figo_category": "normal"})])
    assert len(ev.not_assessed) == 4 and all("not done" in m for m in ev.not_assessed)
    assert evaluate([]).not_assessed == ["No visit recorded"]


def test_l15_parent_text_has_no_diagnosis():
    ev = evaluate([visit(ctg={"figo_category": "pathological"}, heart_us={"ctar": 0.5, "heart_found": True,
                                                                          "low_reliability": False},
                         head_us={"hc_z": -3, "plane_ok": True}, maternal={"maternal_risk": "high risk"},
                         heartbeat={"fhr_bpm": 90, "fhr_coverage": 1})])
    banned = ("disease", "abnormal", "acid", "hypox", "defect", "diagnosed", "enlarged", "pathological",
              "cardiomegaly", "microcephal", "centile", "bpm")
    assert len(ev.alerts) == 5
    for a in ev.alerts:
        assert not any(b in a.parent_text.lower() for b in banned), a.parent_text
        assert a.next_step and "GA " in a.reason


def test_l16_history_replays_each_visit():
    v = [visit(0, 200, ctg={"figo_category": "suspicious"}), visit(7, 207, ctg={"figo_category": "normal"})]
    assert [a.rule for a in evaluate_each_visit(v)] == ["A2"]
    assert evaluate(v).alerts == []                    # the latest visit is normal
