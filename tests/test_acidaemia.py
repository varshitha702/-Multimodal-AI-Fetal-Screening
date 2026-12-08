"""M1b acidaemia model (B01-B10): outcome threshold, split integrity, metric helpers, committed outputs."""
import json

import numpy as np
import pandas as pd
import pytest

from ml.acidaemia import (
    ACIDAEMIA_PH,
    FEATURE_NAMES,
    FEATURES_CSV,
    ROOT,
    SPLIT_PATH,
    build_dataset,
    calibration,
    label,
    make_split,
    sens_spec,
    wilson_ci,
    youden_threshold,
)


def test_b01_outcome_threshold_chudacek_2014():
    # Chudáček 2014: "pH ≤7.05 ... is used as a threshold by most studies"
    assert ACIDAEMIA_PH == 7.05
    assert label([7.04, 7.05, 7.051, 7.30]).tolist() == [1, 1, 0, 0]


def test_b02_split_disjoint_stratified_deterministic():
    y = pd.Series(np.r_[np.ones(44), np.zeros(508)].astype(int), index=np.arange(1000, 1552))
    a, b = make_split(y), make_split(y)
    pd.testing.assert_frame_equal(a, b)
    assert a.record.is_unique and set(a.record) == set(y.index)
    test = a[a.split == "test"]
    assert len(test) == 138 and test.y.sum() == 11
    tr = a[a.split == "train"]
    assert set(tr.fold) == {0, 1, 2, 3, 4} and (a[a.split == "test"].fold == -1).all()
    assert tr.groupby("fold").y.sum().between(6, 7).all()


def test_b03_wilson_ci():
    lo, hi = wilson_ci(6, 11)
    assert lo == pytest.approx(0.2801, abs=1e-3) and hi == pytest.approx(0.7873, abs=1e-3)
    assert wilson_ci(0, 10)[0] == pytest.approx(0.0, abs=1e-12)


def test_b04_youden_and_sens_spec():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    t = youden_threshold(y, p)
    assert 0.3 < t <= 0.7
    r = sens_spec(y, p, t)
    assert r["sensitivity"] == 1 and r["specificity"] == 1 and (r["tp"], r["fp"]) == (3, 0)


def test_b05_calibration_perfect_and_off():
    y = np.array([0] * 50 + [1] * 50)
    assert calibration(y, y.astype(float))["brier"] == 0
    c = calibration(y, np.full(100, 0.5))
    assert c["brier"] == pytest.approx(0.25) and c["ece"] >= 0


def test_b06_build_dataset_uses_stage1_else_full(tmp_path):
    base = {"ph": 7.2, "duration_min": 60.0, "figo_category": "normal", "accelerations": 6, "decelerations": 3}
    cols = {c: 0.0 for c in ["decel_variable", "decel_late_type", "decel_prolonged", "decel_over_5min",
                             "decel_total_area_bpm_min", "baseline_bpm", "variability_bpm",
                             "reduced_variability_longest_min", "increased_variability_longest_min",
                             "tachycardia_longest_min", "bradycardia_longest_min", "contractions_per_10min",
                             "signal_loss_pct"]}
    rows = [{**base, **cols, "record": 1, "segment": "full", "duration_min": 80.0},
            {**base, **cols, "record": 1, "segment": "stage1", "ph": 7.0},
            {**base, **cols, "record": 2001, "segment": "full", "duration_min": 30.0}]
    p = tmp_path / "f.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    d = build_dataset(p)
    assert d.loc[1, "segment"] == "stage1" and d.loc[1, "y"] == 1 and d.loc[1, "accelerations_per_h"] == 6
    assert d.loc[2001, "segment"] == "full" and d.loc[2001, "accelerations_per_h"] == 12
    assert list(d.columns[3:]) == FEATURE_NAMES


needs_outputs = pytest.mark.skipif(not (ROOT / "outputs" / "ctu_metrics.json").is_file(), reason="run train first")


@needs_outputs
def test_b07_committed_split_matches_rebuild():
    committed = pd.read_csv(SPLIT_PATH)
    assert committed.record.is_unique and len(committed) == 552
    assert committed.groupby("split").y.agg(["size", "sum"]).to_dict() == \
        {"size": {"test": 138, "train": 414}, "sum": {"test": 11, "train": 33}}
    if FEATURES_CSV.is_file():
        rebuilt = make_split(build_dataset()["y"])
        pd.testing.assert_frame_equal(rebuilt.reset_index(drop=True), committed.reset_index(drop=True),
                                      check_dtype=False)


@needs_outputs
def test_b08_test_predictions_only_test_records():
    pred = pd.read_csv(ROOT / "outputs" / "ctu_test_predictions.csv")
    split = pd.read_csv(SPLIT_PATH).set_index("record")
    assert (split.loc[pred.record, "split"] == "test").all() and len(pred) == 138


@needs_outputs
def test_b09_metrics_file_consistent():
    m = json.loads((ROOT / "outputs" / "ctu_metrics.json").read_text())
    t = m["test"]["chosen_model"]
    assert m["n"] == {"train": 414, "train_pos": 33, "test": 138, "test_pos": 11}
    assert t["tp"] + t["fn"] == 11 and t["tn"] + t["fp"] == 127
    assert t["auc_ci95"][0] <= t["auc"] <= t["auc_ci95"][1]
    assert m["chosen"]["selected_by"].startswith("mean CV AUC on training")


@needs_outputs
def test_b10_model_file_reproduces_logreg_scores():
    """The exported logistic-regression parameters reproduce the test scores without sklearn."""
    meta = json.loads((ROOT / "outputs" / "ctu_acidaemia_model.json").read_text())
    pred = pd.read_csv(ROOT / "outputs" / "ctu_test_predictions.csv")
    if not FEATURES_CSV.is_file():
        pytest.skip("needs outputs/ctu_features.csv")
    d = build_dataset().loc[pred.record, FEATURE_NAMES].to_numpy(float)
    lr = meta["logreg"]
    x = np.where(np.isnan(d), lr["imputer_median"], d)
    z = (x - lr["scaler_mean"]) / lr["scaler_scale"] @ np.array(lr["coef"]) + lr["intercept"]
    np.testing.assert_allclose(1 / (1 + np.exp(-z)), pred.score_logreg, rtol=1e-6)


@pytest.mark.skipif(not (ROOT / "outputs" / "ctu_confound.json").is_file(), reason="run ml.acidaemia_confound first")
def test_b11_confound_check_recorded():
    """The cut decision rests on these numbers: FHR features alone are at chance in vaginal stage-1 records."""
    c = json.loads((ROOT / "outputs" / "ctu_confound.json").read_text())
    g = c["groups"]
    assert g["vaginal_stage1"]["n"] + g["caesarean_whole_record"]["n"] == 414
    assert g["vaginal_stage1"]["acidaemic"] + g["caesarean_whole_record"]["acidaemic"] == 33
    assert g["caesarean_whole_record"]["signal_loss_pct_median"] > g["vaginal_stage1"]["signal_loss_pct_median"]
    honest = c["cv"]["vaginal_stage1_without_signal_loss"]
    assert max(m["cv_auc_mean"] for m in honest.values()) < 0.6
