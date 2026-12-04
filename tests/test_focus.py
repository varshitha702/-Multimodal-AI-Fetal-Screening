"""Tests for the FOCUS heart dataset helpers and the leakage-safe split (ml/focus.py), IDs H01-H09."""
import math

import numpy as np
import pandas as pd
import pytest

from ml.focus import (
    FOCUS_DIR,
    SPLIT_PATH,
    Ellipse,
    ctr_area,
    ctr_diameter,
    ctr_precision,
    load_index,
    load_split,
    make_split,
    parse_ellipse_file,
    pixel_hash,
)

HAVE_FOCUS = (FOCUS_DIR / "testing" / "images").is_dir()


def test_h01_parse_ellipse_file(tmp_path):
    f = tmp_path / "001.txt"
    f.write_text("498.3 346.9 83.7 68.6 67.4 cardiac\n461.6 415.6 176.8 175.6 111.1 thoracic\n")
    ell = parse_ellipse_file(f)
    assert ell["cardiac"] == Ellipse(498.3, 346.9, 83.7, 68.6, 67.4)
    assert ell["thorax"].a == 176.8  # the toolkit's "thoracic" name is accepted
    f.write_text("1 2 3 4 5 cardiac\n")
    with pytest.raises(ValueError, match="missing"):
        parse_ellipse_file(f)
    f.write_text("1 2 3 cardiac\n")
    with pytest.raises(ValueError, match="expected"):
        parse_ellipse_file(f)


def test_h02_ctr_uses_minor_axes_whatever_the_order():
    heart = Ellipse(0, 0, 80.0, 60.0, 10)
    thorax = Ellipse(0, 0, 150.0, 170.0, 90)  # b is the major axis here, as in 35 FOCUS thorax ellipses
    assert ctr_diameter(heart, thorax) == pytest.approx(60 / 150)
    swapped = Ellipse(0, 0, 60.0, 80.0, 100)
    assert ctr_diameter(swapped, thorax) == pytest.approx(ctr_diameter(heart, thorax))
    with pytest.raises(ValueError):
        ctr_diameter(heart, Ellipse(0, 0, 0, 0, 0))


def test_h03_ctr_area_is_ellipse_area_ratio():
    heart, thorax = Ellipse(0, 0, 80, 60, 0), Ellipse(0, 0, 170, 150, 0)
    assert heart.area == pytest.approx(math.pi * 80 * 60)
    assert ctr_area(heart, thorax) == pytest.approx((80 * 60) / (170 * 150))


def test_h04_ctr_precision_matches_paper_formula():
    assert ctr_precision(0.44, 0.44) == 1.0
    assert ctr_precision(0.40, 0.50) == pytest.approx(0.8)
    assert ctr_precision(0.60, 0.50) == pytest.approx(0.8)


def test_h05_pixel_hash_detects_identical_pixels_only():
    a = np.arange(12, dtype=np.uint8).reshape(3, 4)
    assert pixel_hash(a) == pixel_hash(a.copy())
    assert pixel_hash(a) != pixel_hash(a.reshape(4, 3))
    b = a.copy()
    b[0, 0] += 1
    assert pixel_hash(a) != pixel_hash(b)


def _fake_index():
    rows = [
        # (official split, case, hash, patient)
        ("train", "001", "h1", 1), ("train", "002", "h1", 1),  # same image twice in train
        ("train", "003", "h2", 2), ("test", "001", "h2", 2),    # same image in train and test
        ("val", "001", "h3", 3), ("train", "004", "h4", 3),     # different images, same patient in val and train
        ("test", "002", "h5", 4), ("val", "002", "h6", 5),
    ]
    return pd.DataFrame([{"official_split": s, "case": c, "pixel_hash": h, "patient": p, "image": f"{s}/{c}.png",
                          "ctr": 0.44} for s, c, h, p in rows]).astype({"patient": "Int64"})


def test_h06_split_removes_duplicates_and_patient_leakage_but_keeps_test():
    df = make_split(_fake_index())
    kept = df[df["keep"]]
    assert kept["pixel_hash"].is_unique
    assert (kept.groupby("patient")["split"].nunique() == 1).all()
    assert len(kept[kept["split"] == "test"]) == 2  # official test images are never dropped
    reasons = dict(zip(df["image"], df["drop_reason"], strict=True))
    assert reasons["train/002.png"] == "duplicate of train/001.png"
    assert reasons["train/003.png"] == "duplicate of test/001.png"
    assert reasons["train/004.png"] == "patient also in a higher-priority split"
    assert make_split(_fake_index())["keep"].tolist() == df["keep"].tolist()  # deterministic


def test_h07_unmatched_images_are_their_own_group():
    idx = _fake_index()
    idx["patient"] = pd.array([None] * len(idx), dtype="Int64")
    kept = make_split(idx).query("keep")
    assert len(kept) == idx["pixel_hash"].nunique()  # only exact duplicates removed


@pytest.mark.skipif(not SPLIT_PATH.is_file(), reason="split not generated")
def test_h08_committed_split_is_leakage_free():
    full = load_split(keep_only=False)
    kept = load_split()
    assert len(full) == 300 and len(kept) == 296
    assert full["fpdb_image"].notna().all()  # every FOCUS image is a FETAL_PLANES_DB image
    assert kept["pixel_hash"].is_unique
    assert (kept.groupby("patient")["split"].nunique() == 1).all()
    assert kept["split"].value_counts().to_dict() == {"train": 196, "val": 50, "test": 50}
    assert (kept[kept["split"] == "test"]["official_split"] == "test").all()
    assert kept["ctr"].between(0.2, 0.8).all() and kept["ctar"].between(0.05, 0.6).all()


@pytest.mark.skipif(not (HAVE_FOCUS and SPLIT_PATH.is_file()), reason="FOCUS dataset not downloaded")
def test_h09_committed_split_matches_regeneration_from_annotations():
    index = load_index()
    committed = load_split(keep_only=False)
    assert index["image"].tolist() == committed["image"].tolist()
    assert np.allclose(index["ctr"], committed["ctr"], rtol=1e-4)
    assert index["pixel_hash"].tolist() == committed["pixel_hash"].tolist()
    first = index.iloc[0]
    assert first["image"] == "training/images/001.png"
    assert first["ctr"] == pytest.approx(68.6 / 175.6, rel=1e-6)  # minor axes from the file read above
