"""M4 maternal risk classifier (K01-K08): leakage-safe split, calibration helpers, explanations, committed outputs."""
import json

import numpy as np
import pandas as pd
import pytest

from ml.maternal_model import SPLIT_PATH, apply_temperature, ece_top, make_split, temperature, top_factors
from ml.maternal_risk import CLASSES, FEATURES, TARGET

ROOT = SPLIT_PATH.parents[2]


def synthetic(n_vectors: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for v in range(n_vectors):
        feats = dict(zip(FEATURES, [20 + v, 100 + v % 7, 70, 6.0 + v % 5, 98.0, 70 + v % 3], strict=True))
        label = CLASSES[v % 3]
        rows += [{**feats, TARGET: label}] * int(rng.integers(1, 4))          # exact copies
        if v % 10 == 0:
            rows.append({**feats, TARGET: CLASSES[(v + 1) % 3]})             # conflicting label
    return pd.DataFrame(rows)


def test_k01_split_keeps_each_feature_vector_in_one_split():
    df = synthetic()
    s = make_split(df)
    assert len(s) == len(df.drop_duplicates())                               # copies dropped
    assert (s.groupby(FEATURES)["split"].nunique() == 1).all()               # incl. conflicting labels
    assert set(s.split) == {"train", "val", "test"}


def test_k02_split_is_deterministic():
    pd.testing.assert_frame_equal(make_split(synthetic()), make_split(synthetic()))


def test_k03_ece_perfect_and_overconfident():
    y = np.array([0, 1, 2, 0])
    assert ece_top(y, np.eye(3)[y]) == pytest.approx(0.0)
    p = np.tile([0.9, 0.05, 0.05], (4, 1))                                  # 90 % confident, 50 % right
    assert ece_top(np.array([0, 0, 1, 2]), p) == pytest.approx(0.4)


def test_k04_temperature_scaling():
    p = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    np.testing.assert_allclose(apply_temperature(p, 1.0), p, atol=1e-9)
    assert np.allclose(apply_temperature(p, 2.0).sum(1), 1)
    rng = np.random.default_rng(1)
    y = rng.integers(0, 3, 300)
    over = np.full((300, 3), 0.01)
    over[np.arange(300), np.where(rng.random(300) < 0.6, y, (y + 1) % 3)] = 0.98   # 98 % sure, 60 % right
    assert temperature(over, y) > 1.0


def test_k05_top_factors_order_and_direction():
    f = top_factors(np.array([0.1, -2.0, 0.0, 1.5, 0.0, 0.2]), dict(zip(FEATURES, range(6), strict=True)), k=2)
    assert [x["feature"] for x in f] == ["SystolicBP", "BS"]
    assert [x["direction"] for x in f] == ["lowers", "raises"]


def test_k06_committed_split():
    s = pd.read_csv(SPLIT_PATH)
    assert len(s) == 452 and (s.groupby(FEATURES)["split"].nunique() == 1).all()
    assert s.split.value_counts().to_dict() == {"train": 273, "val": 90, "test": 89}


needs_metrics = pytest.mark.skipif(not (ROOT / "outputs" / "maternal_metrics.json").is_file(),
                                   reason="run python -m ml.maternal_model")


@needs_metrics
def test_k07_metrics_consistent():
    m = json.loads((ROOT / "outputs" / "maternal_metrics.json").read_text())
    c = m["test"]["chosen"]
    assert np.sum(c["confusion_matrix"]) == 89
    assert c["macro_f1_ci95"][0] <= c["macro_f1"] <= c["macro_f1_ci95"][1]
    assert m["chosen"]["selected_by"] == "validation macro-F1"
    assert c["macro_f1"] > m["test"]["majority_class_macro_f1"]


@needs_metrics
def test_k08_naive_row_split_is_inflated_by_copies():
    m = json.loads((ROOT / "outputs" / "maternal_metrics.json").read_text())
    naive = m["naive_row_split_for_comparison"]
    assert naive["test_rows_with_identical_features_in_train"] > naive["test_rows"] / 2
    assert naive["macro_f1"] > m["test"]["chosen"]["macro_f1"]
