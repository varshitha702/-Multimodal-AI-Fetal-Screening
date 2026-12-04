"""Tests for heart / head / re-acquire routing (ml/routing.py), IDs R01-R07."""
import pytest

from ml.planes import PLANES
from ml.routing import ROUTING_CALIBRATION_PATH, choose_threshold, load_routing_calibration, route

TT_T, HEART_T = 0.14, 0.92


def probs(**kw):
    p = dict.fromkeys(PLANES, 0.0)
    p.update({k.replace("_", " "): v for k, v in kw.items()})
    return p


def test_r01_trans_thalamic_head_goes_to_head():
    d = route(probs(Fetal_brain=0.98), tt_probability=0.7, tt_threshold=TT_T, heart_threshold=HEART_T)
    assert d.analysis_type == d.detected == "head" and not d.overridden


def test_r02_confident_thorax_goes_to_heart():
    d = route(probs(Fetal_thorax=0.97), 0.0, TT_T, HEART_T)
    assert d.analysis_type == "heart" and "thorax" in d.message.lower()


def test_r03_threshold_boundary_is_inclusive():
    assert route(probs(Fetal_thorax=HEART_T), 0.0, TT_T, HEART_T).analysis_type == "heart"
    assert route(probs(Fetal_thorax=HEART_T - 1e-4), 0.0, TT_T, HEART_T).analysis_type == "rejected"


def test_r04_other_planes_are_rejected_with_reason():
    d = route(probs(Fetal_femur=0.99), 0.0, TT_T, HEART_T)
    assert d.analysis_type == "rejected" and "fetal femur" in d.message and "re-acquire" in d.message


def test_r05_user_choice_overrides_and_keeps_detection():
    d = route(probs(Fetal_femur=0.99), 0.0, TT_T, HEART_T, requested="heart")
    assert d.analysis_type == "heart" and d.detected == "rejected" and d.overridden
    same = route(probs(Fetal_thorax=0.99), 0.0, TT_T, HEART_T, requested="heart")
    assert not same.overridden
    with pytest.raises(ValueError):
        route(probs(), 0.0, TT_T, HEART_T, requested="lung")


def test_r06_choose_threshold_keeps_target_recall():
    scores = [0.99, 0.98, 0.97, 0.95, 0.90, 0.80, 0.60, 0.50, 0.40, 0.30]
    t = choose_threshold(scores, [True] * 10, target_recall=0.8)
    assert t == 0.50 and sum(s >= t for s in scores) / 10 >= 0.8  # 8 of 10 must pass
    assert choose_threshold([0.9, 0.1], [True, False], 0.95) == 0.9
    with pytest.raises(ValueError):
        choose_threshold([0.5], [False])


@pytest.mark.skipif(not ROUTING_CALIBRATION_PATH.is_file(), reason="routing not calibrated")
def test_r07_committed_calibration_meets_its_rule():
    cal = load_routing_calibration()
    assert 0.5 < cal["heart_threshold"] < 1
    assert cal["validation"]["thorax_recall"] >= 0.95
    assert cal["validation"]["non_thorax_routed_to_heart"] < 0.02
