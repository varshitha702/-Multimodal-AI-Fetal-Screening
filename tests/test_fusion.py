"""Tests for the rule-based Fetal health summary (ml/fusion.py): every rule R1-R9 and the edge cases (F01-F28)."""
import pytest

from ml.fusion import CAVEATS, CTAR_NORMAL_BELOW, RULES, SECTIONS, ScreeningInput, summarize

HEAD_NORMAL = dict(analysis_type="head", plane_status="pass", hc_z_score=0.3, hc_centile=61.8, low_reliability=False,
                   ctg_class="Normal", ctg_probability=0.98)
HEART_NORMAL = dict(analysis_type="heart", heart_detected=True, ctr=0.44, ctr_sd=0.01, ctar=0.24,
                    heart_low_reliability=False, ctg_class="Normal", ctg_probability=0.98)


# ---------------------------------------------------------------- head image (rules carried over from brief 2)

def test_F01_routine_when_everything_unremarkable():
    s = summarize(ScreeningInput(**HEAD_NORMAL))
    assert s.level == "Routine" and s.drivers == []
    assert len(s.unremarkable) == 4
    assert s.not_assessed == ["Heart ultrasound (no four-chamber image analysed)"]  # a head image has no CTR


def test_F02_R1_pathological_ctg_always_escalates():
    s = summarize(ScreeningInput(**{**HEAD_NORMAL, "ctg_class": "Pathological", "ctg_probability": 0.97}))
    assert s.level == "Urgent review"
    assert s.drivers[0].rule == "R1" and "Pathological (p = 0.97)" in s.drivers[0].finding


def test_F03_R1_wins_and_is_listed_first():
    s = summarize(ScreeningInput(analysis_type="head", plane_status="warn", hc_z_score=-2.5, low_reliability=True,
                                 ctg_class="Pathological"))
    assert s.level == "Urgent review"
    assert [d.rule for d in s.drivers][0] == "R1" and {d.rule for d in s.drivers} == {"R1", "R6", "R7", "R8"}


def test_F04_R2_suspect_ctg():
    assert summarize(ScreeningInput(**{**HEAD_NORMAL, "ctg_class": "Suspect"})).level == "Review recommended"


@pytest.mark.parametrize("z, side", [(-1.9, "below the 3rd"), (2.4, "above the 97th")])
def test_F05_R6_hc_outside_p3_p97(z, side):
    s = summarize(ScreeningInput(**{**HEAD_NORMAL, "hc_z_score": z}))
    assert s.level == "Review recommended" and s.drivers[0].rule == "R6" and side in s.drivers[0].finding
    assert s.drivers[0].section == "Growth"


def test_F06_R6_boundary_is_inclusive_of_normal_range():
    assert summarize(ScreeningInput(**{**HEAD_NORMAL, "hc_z_score": 1.88})).level == "Routine"
    assert summarize(ScreeningInput(**{**HEAD_NORMAL, "hc_z_score": -1.88})).level == "Routine"


@pytest.mark.parametrize("extra, text", [({"measurement_withheld": True, "hc_z_score": None}, "withheld"),
                                         ({"plane_overridden": True}, "override")])
def test_F07_R7_plane_warning(extra, text):
    s = summarize(ScreeningInput(**{**HEAD_NORMAL, "plane_status": "warn", **extra}))
    assert s.level == "Review recommended" and s.drivers[0].rule == "R7" and text in s.drivers[0].finding


def test_F08_R8_hc_low_reliability():
    s = summarize(ScreeningInput(**{**HEAD_NORMAL, "low_reliability": True}))
    assert s.level == "Review recommended" and s.drivers[0].rule == "R8"


def test_F09_missing_inputs_are_listed_not_assumed_normal():
    s = summarize(ScreeningInput(ctg_class="Normal"))
    assert s.level == "Routine"
    assert any("Heart ultrasound" in m for m in s.not_assessed)
    assert any("HC centile" in m for m in s.not_assessed)
    assert "Ultrasound image (none analysed)" in s.not_assessed


def test_F10_ultrasound_only_and_ctg_only():
    us = summarize(ScreeningInput(analysis_type="head", plane_status="pass", low_reliability=False))
    assert us.level == "Routine" and any("heart rate" in m for m in us.not_assessed)
    assert summarize(ScreeningInput(ctg_class="Pathological")).level == "Urgent review"


def test_F11_no_input_is_insufficient_data():
    s = summarize(ScreeningInput())
    assert s.level == "Insufficient data" and len(s.not_assessed) == 4


def test_F12_unavailable_plane_check_is_not_assessed():
    s = summarize(ScreeningInput(analysis_type="head", plane_status="unavailable", ctg_class="Normal"))
    assert "Standard-plane check" in s.not_assessed


def test_F13_caveats_state_different_patients_ctr_reference_and_chd_phase2():
    c = summarize(ScreeningInput(**HEART_NORMAL)).caveats
    assert any("different patients" in x and "FOCUS" in x for x in c)
    assert any("ASE 2023" in x and "0.34" in x for x in c)
    assert any("congenital heart disease" in x and "Phase-2" in x for x in c)
    assert CAVEATS == c


def test_F14_unknown_values_rejected():
    for bad in ({"ctg_class": "Bad"}, {"plane_status": "maybe"}, {"analysis_type": "lung"}):
        with pytest.raises(ValueError):
            summarize(ScreeningInput(**bad))


# ---------------------------------------------------------------- heart first (brief 3)

def test_F15_heart_image_routine_diameter_ratio_information_only():
    s = summarize(ScreeningInput(**HEART_NORMAL))
    assert s.level == "Routine" and s.drivers == []
    assert len(s.informational) == 1 and "0.440 ± 0.010" in s.informational[0]
    assert "not classified" in s.informational[0]
    assert {d.input for d in s.unremarkable} == {"Fetal heart rate (CTG)", "Heart size",
                                                 "Heart measurement reliability", "Ultrasound view"}


@pytest.mark.parametrize("ctr", [0.2, 0.44, 0.75])
def test_F16_R3_not_active_any_ctr_value_keeps_the_level(ctr):
    assert summarize(ScreeningInput(**{**HEART_NORMAL, "ctr": ctr})).level == "Routine"


def test_F17_R4_heart_not_found_on_heart_image():
    s = summarize(ScreeningInput(**{**HEART_NORMAL, "heart_detected": False, "ctr": None}))
    assert s.level == "Review recommended" and s.drivers[0].rule == "R4" and s.drivers[0].section == "Heart"
    assert s.informational == []


def test_F18_R5_heart_low_reliability():
    s = summarize(ScreeningInput(**{**HEART_NORMAL, "heart_low_reliability": True}))
    assert s.level == "Review recommended" and s.drivers[0].rule == "R5"


def test_F19_pathological_ctg_still_escalates_with_heart_image():
    s = summarize(ScreeningInput(**{**HEART_NORMAL, "ctg_class": "Pathological", "heart_low_reliability": True}))
    assert s.level == "Urgent review" and [d.rule for d in s.drivers] == ["R1", "R5"]


def test_F20_R7_rejected_view():
    s = summarize(ScreeningInput(analysis_type="rejected", ctg_class="Normal"))
    assert s.level == "Review recommended" and s.drivers[0].rule == "R7"
    assert any("Heart ultrasound" in m for m in s.not_assessed)


def test_F21_sections_are_heart_growth_quality_in_order():
    s = summarize(ScreeningInput(**HEAD_NORMAL))
    assert [x.name for x in s.sections] == SECTIONS == ["Heart", "Growth", "Image quality"]
    heart = s.sections[0]
    assert [f.input for f in heart.findings] == ["Fetal heart rate (CTG)"]
    assert heart.not_assessed == ["Heart ultrasound (no four-chamber image analysed)"]


def test_F22_drivers_of_equal_level_are_ordered_heart_first():
    s = summarize(ScreeningInput(analysis_type="head", plane_status="warn", hc_z_score=2.5, low_reliability=False,
                                 ctg_class="Suspect"))
    assert [d.section for d in s.drivers] == ["Heart", "Growth", "Image quality"]


def test_F23_heart_image_without_tta_lists_uncertainty_as_not_assessed():
    s = summarize(ScreeningInput(**{**HEART_NORMAL, "heart_low_reliability": None, "ctg_class": None}))
    assert s.level == "Routine"
    assert "Heart measurement uncertainty (TTA not run)" in s.not_assessed


def test_F24_nine_rules_documented_and_r3_cites_ase():
    assert len(RULES) == 9 and [r.split()[0] for r in RULES] == [f"R{i}" for i in range(1, 10)]
    assert "area ratio" in RULES[2] and "ASE 2023" in RULES[2] and "0.34" in RULES[2]


# ---------------------------------------------------------------- R3 heart size (brief 4, #30)

def test_F25_ctar_threshold_is_ase_2023():
    # Moon-Grady et al., J Am Soc Echocardiogr 2023, Table 3: "cardiothoracic area ratio (normal <0.34)"
    assert CTAR_NORMAL_BELOW == 0.34


@pytest.mark.parametrize(("ctar", "level"), [(0.339, "Routine"), (0.34, "Review recommended"),
                                             (0.45, "Review recommended")])
def test_F26_R3_area_ratio_on_reliable_measurement(ctar, level):
    s = summarize(ScreeningInput(**{**HEART_NORMAL, "ctar": ctar}))
    assert s.level == level
    if level != "Routine":
        assert s.drivers[0].rule == "R3" and "ASE 2023" in s.drivers[0].finding


def test_F27_R3_not_applied_when_measurement_unreliable():
    s = summarize(ScreeningInput(**{**HEART_NORMAL, "ctar": 0.46, "heart_low_reliability": True}))
    assert [d.rule for d in s.drivers] == ["R5"]
    assert any("unreliable" in i for i in s.informational)


def test_F28_R3_without_tta_says_uncertainty_not_checked():
    s = summarize(ScreeningInput(**{**HEART_NORMAL, "ctar": 0.40, "heart_low_reliability": None}))
    assert s.drivers[0].rule == "R3" and "uncertainty not checked" in s.drivers[0].finding
    s2 = summarize(ScreeningInput(**{**HEART_NORMAL, "ctar": None}))
    assert "Heart size (area ratio not measured)" in s2.not_assessed
