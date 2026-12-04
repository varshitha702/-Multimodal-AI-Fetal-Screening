"""Tests for the heart/thorax segmentation pipeline and CTR measurement (ml/heart.py), IDs H10-H18."""
import cv2
import numpy as np
import pytest
import torch

from ml.evaluate_heart import agreement, dice, ellipse_mask, hd95
from ml.focus import FOCUS_DIR, SPLIT_PATH, Ellipse, ctr_area, ctr_diameter, load_split
from ml.heart import FocusDataset, HeartSegmenter, load_masks, measure, resize_masks
from ml.model import UNet

HAVE_FOCUS = (FOCUS_DIR / "testing" / "images").is_dir() and SPLIT_PATH.is_file()


def _ellipse(shape, x, y, a, b, theta):
    m = np.zeros(shape, np.uint8)
    cv2.ellipse(m, (x, y), (a, b), theta, 0, 360, 1, -1)
    return m


def test_h10_unet_two_channels_and_head_model_unchanged():
    x = torch.zeros(2, 1, 64, 64)
    assert UNet(out_channels=2)(x).shape == (2, 2, 64, 64)
    assert UNet()(x).shape == (2, 1, 64, 64)  # HC18 checkpoint layout still loads
    assert set(UNet().state_dict()) == set(UNet(out_channels=2).state_dict())


def test_h11_measure_recovers_ctr_from_ideal_masks():
    h, w = 400, 600
    heart = _ellipse((h, w), 300, 200, 60, 45, 30)
    thorax = _ellipse((h, w), 300, 210, 150, 130, 100)
    m = measure(np.stack([heart, thorax]).astype(np.float32), (w, h))
    expected = ctr_diameter(Ellipse(0, 0, 60, 45, 0), Ellipse(0, 0, 150, 130, 0))
    assert m.ctr == pytest.approx(expected, abs=0.01)
    assert m.ctar == pytest.approx(ctr_area(Ellipse(0, 0, 60, 45, 0), Ellipse(0, 0, 150, 130, 0)), abs=0.01)
    assert m.heart_inside_thorax == pytest.approx(1.0)
    assert m.masks.shape == (2, h, w)


def test_h12_measure_from_low_resolution_map_rescales_to_original():
    h, w = 500, 700  # non-square original, network map 128 x 128
    heart = _ellipse((h, w), 350, 250, 70, 50, 0)
    thorax = _ellipse((h, w), 350, 250, 180, 160, 0)
    small = resize_masks(np.stack([heart, thorax]), 128)
    m = measure(small, (w, h))
    assert m.cardiac.semi_minor == pytest.approx(50, rel=0.05)
    assert m.thorax.semi_minor == pytest.approx(160, rel=0.05)
    assert m.ctr == pytest.approx(50 / 160, abs=0.02)


def test_h13_measure_without_heart_gives_no_ratio():
    h, w = 300, 300
    thorax = _ellipse((h, w), 150, 150, 100, 90, 0)
    m = measure(np.stack([np.zeros((h, w), np.float32), thorax.astype(np.float32)]), (w, h))
    assert m.cardiac is None and m.ctr is None and m.ctar is None
    assert m.thorax is not None


def test_h14_load_masks_rejects_empty_and_misplaced_masks(tmp_path):
    folder = tmp_path / "testing" / "annfiles_mask"
    folder.mkdir(parents=True)
    thorax = _ellipse((100, 100), 50, 50, 40, 40, 0) * 255
    cv2.imwrite(str(folder / "001-thorax.png"), thorax)
    cv2.imwrite(str(folder / "001-cardiac.png"), np.zeros((100, 100), np.uint8))
    with pytest.raises(ValueError, match="empty cardiac"):
        load_masks("testing/images/001.png", tmp_path)
    cv2.imwrite(str(folder / "001-cardiac.png"), _ellipse((100, 100), 92, 92, 7, 7, 0) * 255)  # outside thorax
    with pytest.raises(ValueError, match="inside the thorax"):
        load_masks("testing/images/001.png", tmp_path)
    cv2.imwrite(str(folder / "001-cardiac.png"), _ellipse((100, 100), 50, 50, 15, 12, 0) * 255)
    assert load_masks("testing/images/001.png", tmp_path).shape == (2, 100, 100)


def test_h15_segmentation_metrics():
    a = _ellipse((200, 200), 100, 100, 50, 50, 0).astype(bool)
    assert dice(a, a) == 1.0 and hd95(a, a) == 0.0
    b = np.roll(a, 4, axis=1)
    assert 0.9 < dice(a, b) < 1.0
    assert hd95(a, b) == pytest.approx(4, abs=1)
    assert np.isnan(hd95(a, np.zeros_like(a)))
    e = ellipse_mask((200, 200), 100.2, 99.8, 50.4, 30.0, 10.0)
    assert e.sum() == pytest.approx(np.pi * 50 * 30, rel=0.03)


def test_h16_agreement_statistics():
    ref = np.array([0.40, 0.45, 0.50, 0.42])
    pred = ref + np.array([0.01, -0.01, 0.02, 0.0])
    out = agreement(pred, ref)
    assert out["mae"] == pytest.approx(0.01)
    assert out["bias"] == pytest.approx(0.005)
    assert out["loa_low"] < out["bias"] < out["loa_high"]


def test_h17_segmenter_runs_from_checkpoint(tmp_path):
    ckpt = tmp_path / "heart.pth"
    torch.save({"model_state_dict": UNet(out_channels=2).state_dict(), "image_size": 64, "epoch": 0}, ckpt)
    seg = HeartSegmenter(ckpt, device="cpu")
    m = seg.predict(np.random.default_rng(0).integers(0, 255, (90, 120), dtype=np.uint8))
    assert m.masks.shape == (2, 90, 120) and m.prob.shape == (2, 90, 120)
    assert 0.0 <= m.confidence <= 1.0
    with pytest.raises(ValueError):
        seg.predict(np.zeros((10, 10, 3), np.uint8))


@pytest.mark.skipif(not HAVE_FOCUS, reason="FOCUS dataset not downloaded")
def test_h18_dataset_masks_are_non_empty_and_augmentation_keeps_channels():
    rows = load_split()
    ds = FocusDataset(rows[rows.split == "val"].head(4), size=128, train=True, seed=3)
    for i in range(len(ds)):
        x, y = ds[i]
        assert x.shape == (1, 128, 128) and y.shape == (2, 128, 128)
        assert (y.sum((1, 2)) > 0).all()
        assert y[0].sum() < y[1].sum()  # heart smaller than thorax


def test_h19_heart_tta_runs_all_passes(tmp_path):
    from ml.heart import heart_tta
    from ml.uncertainty import TRANSFORMS

    ckpt = tmp_path / "heart.pth"
    torch.save({"model_state_dict": UNet(out_channels=2).state_dict(), "image_size": 64, "epoch": 0}, ckpt)
    seg = HeartSegmenter(ckpt, device="cpu")
    r = heart_tta(seg, np.random.default_rng(1).integers(0, 255, (80, 100), dtype=np.uint8))
    assert r.n_passes == len(TRANSFORMS) == len(r.ctr_passes)
    assert r.std_map.shape == (2, 80, 100)
    assert 0.0 <= r.disagreement_fraction <= 1.0


def test_h20_reliability_reasons_use_validation_thresholds():
    from ml.heart import HeartTTAResult, heart_reliability_reasons

    cal = {"thresholds": {"ctr_sd": 0.01, "disagreement_fraction": 0.2}}
    ok = HeartTTAResult([0.44] * 8, 0.44, 0.002, 0.05, np.zeros((2, 4, 4), np.float32), 8)
    assert heart_reliability_reasons(ok, cal) == []
    assert heart_reliability_reasons(ok, None) == []
    bad = HeartTTAResult([0.40, None] + [0.48] * 6, 0.46, 0.03, 0.3, np.zeros((2, 4, 4), np.float32), 8)
    reasons = heart_reliability_reasons(bad, cal)
    assert len(reasons) == 3 and "CTR varies" in reasons[0] and "disagree" in reasons[1]
