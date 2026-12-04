"""Fetal heart module: two-channel U-Net (heart, thorax) on FOCUS four-chamber images -> cardiothoracic ratio.

Pipeline (same idea as the HC pipeline): grayscale image -> resize to ``size x size`` -> U-Net with two sigmoid
channels -> threshold 0.5 -> resize each mask back to the original image -> largest component -> least-squares
ellipse (OpenCV fitEllipse) -> CTR = heart minor axis / thorax minor axis and CTAR = ellipse-area ratio
(definitions and sources in ``ml/focus.py``). FOCUS masks are the filled annotation ellipses, so fitting an
ellipse to the predicted region reproduces how the reference was drawn.

CTR is a ratio of lengths in the same image, so it needs no pixel spacing.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from ml.dataset import augment, preprocess
from ml.focus import FOCUS_DIR, Ellipse, ctr_area, ctr_diameter
from ml.geometry import EllipseFit, fit_ellipse_to_mask, largest_component, resize_to_original
from ml.model import UNet

CHANNELS = ("cardiac", "thorax")


def load_gray(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def mask_path(image_rel: str, structure: str, focus_dir: Path = FOCUS_DIR) -> Path:
    """'testing/images/008.png' -> data/raw/FOCUS/testing/annfiles_mask/008-cardiac.png."""
    folder, _, name = image_rel.split("/")
    return focus_dir / folder / "annfiles_mask" / f"{Path(name).stem}-{structure}.png"


def load_masks(image_rel: str, focus_dir: Path = FOCUS_DIR) -> np.ndarray:
    """Reference masks at original resolution, uint8 0/1, shape (2, H, W) in CHANNELS order.

    Lesson from the HC18 bug: never trust a mask file blindly. Each FOCUS mask must be non-empty and the heart
    must lie (almost) entirely inside the thorax."""
    out = []
    for s in CHANNELS:
        m = load_gray(mask_path(image_rel, s, focus_dir))
        m = (m > 127).astype(np.uint8)
        if not m.any():
            raise ValueError(f"empty {s} mask for {image_rel}")
        out.append(m)
    heart, thorax = out
    inside = (heart & thorax).sum() / heart.sum()
    if inside < 0.95:
        raise ValueError(f"{image_rel}: only {inside:.0%} of the heart mask is inside the thorax mask")
    return np.stack(out)


def resize_masks(masks: np.ndarray, size: int) -> np.ndarray:
    """(2, H, W) 0/1 -> (2, size, size) float32 0/1 (area interpolation, then threshold)."""
    return np.stack([
        (cv2.resize(m.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA) >= 0.5).astype(np.float32)
        for m in masks
    ])


class FocusDataset(Dataset):
    """Rows of ``focus_split.csv`` -> (image[1,S,S], masks[2,S,S]); images and masks are preloaded."""

    def __init__(self, rows: pd.DataFrame, size: int = 384, train: bool = False, seed: int = 0,
                 focus_dir: Path = FOCUS_DIR):
        self.images_rel = rows["image"].tolist()
        self.size, self.train, self.seed, self.epoch = size, train, seed, 0
        self.images = np.stack([preprocess(load_gray(focus_dir / r), size) for r in self.images_rel])
        self.masks = np.stack([resize_masks(load_masks(r, focus_dir), size) for r in self.images_rel])
        assert (self.masks.reshape(len(self.masks), 2, -1).sum(-1) > 0).all(), "empty mask after resizing"

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.images_rel)

    def __getitem__(self, i: int):
        image, masks = self.images[i], self.masks[i]
        if self.train:
            rng = np.random.default_rng((self.seed, self.epoch, i))
            image, hwc = augment(image, np.ascontiguousarray(masks.transpose(1, 2, 0)), rng)
            masks = np.ascontiguousarray(hwc.transpose(2, 0, 1))
        return torch.from_numpy(np.ascontiguousarray(image))[None], torch.from_numpy(masks)


def to_focus_ellipse(fit: EllipseFit) -> Ellipse:
    return Ellipse(fit.cx, fit.cy, fit.semi_major, fit.semi_minor, fit.angle_deg)


@dataclass
class HeartMeasurement:
    cardiac: EllipseFit | None
    thorax: EllipseFit | None
    ctr: float | None   # cardiothoracic diameter ratio (minor axes)
    ctar: float | None  # cardiothoracic area ratio (ellipse areas)
    masks: np.ndarray   # (2, H, W) uint8 at original resolution
    prob: np.ndarray    # (2, H, W) float32 at original resolution
    confidence: float   # mean probability inside the two predicted regions
    heart_inside_thorax: float  # fraction of the heart region inside the thorax region


def measure(prob_small: np.ndarray, original_wh: tuple[int, int]) -> HeartMeasurement:
    """Two-channel probability map at network resolution -> ellipses and ratios at original resolution."""
    w, h = original_wh
    masks, fits = [], []
    for c in range(2):
        m = largest_component(resize_to_original((prob_small[c] >= 0.5).astype(np.uint8), w, h))
        masks.append(m)
        fits.append(fit_ellipse_to_mask(m) if m.any() else None)
    prob = np.stack([cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR) for p in prob_small]).astype(np.float32)
    masks_arr = np.stack(masks)
    cardiac, thorax = fits
    ctr = ctar = None
    if cardiac is not None and thorax is not None:
        ctr = ctr_diameter(to_focus_ellipse(cardiac), to_focus_ellipse(thorax))
        ctar = ctr_area(to_focus_ellipse(cardiac), to_focus_ellipse(thorax))
    region = masks_arr.any(0)
    conf = float(np.concatenate([prob[c][masks_arr[c] > 0] for c in range(2)]).mean()) if region.any() else 0.0
    heart_px = masks_arr[0].sum()
    inside = float((masks_arr[0] & masks_arr[1]).sum() / heart_px) if heart_px else 0.0
    return HeartMeasurement(cardiac, thorax, ctr, ctar, masks_arr, prob, conf, inside)


class HeartSegmenter:
    """Loads the heart U-Net checkpoint once; ``predict(gray)`` -> HeartMeasurement."""

    def __init__(self, checkpoint_path: str | Path, device: str | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        self.image_size = int(ckpt["image_size"])
        self.meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
        self.model = UNet(out_channels=2).to(self.device).eval()
        self.model.load_state_dict(ckpt["model_state_dict"])

    @torch.no_grad()
    def probability_map(self, gray: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(preprocess(gray, self.image_size))[None, None].to(self.device)
        return torch.sigmoid(self.model(x))[0].float().cpu().numpy()

    def predict(self, gray: np.ndarray) -> HeartMeasurement:
        if gray.ndim != 2 or gray.dtype != np.uint8:
            raise ValueError("Expected a 2-D uint8 grayscale image")
        h, w = gray.shape
        return measure(self.probability_map(gray), (w, h))


# ---------------------------------------------------------------- uncertainty (TTA, same transforms as Feature B)
HEART_CALIBRATION_PATH = Path(__file__).resolve().parents[1] / "outputs" / "heart_uncertainty_calibration.json"


@dataclass
class HeartTTAResult:
    ctr_passes: list[float | None]  # one per transform (None: heart or thorax not found in that pass)
    ctr_mean: float | None
    ctr_sd: float | None            # sample SD over passes with a ratio
    disagreement_fraction: float    # heart pixels where the pass masks disagree / union of heart pass masks
    std_map: np.ndarray             # float32 (2, H, W): SD of the probabilities per structure
    n_passes: int


@torch.no_grad()
def heart_tta(segmenter: HeartSegmenter, gray: np.ndarray, transforms=None) -> HeartTTAResult:
    """Run the Feature-B transforms, undo each one on both channels, measure CTR per pass and combine."""
    from ml.uncertainty import TRANSFORMS, apply, undo

    transforms = transforms or TRANSFORMS
    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("Expected a 2-D uint8 grayscale image")
    h, w = gray.shape
    x = preprocess(gray, segmenter.image_size)
    batch = torch.from_numpy(np.stack([apply(x, t) for t in transforms]))[:, None].to(segmenter.device)
    chunk = len(transforms) if batch.device.type == "cuda" else 1  # CPU: single passes are faster (Feature B)
    probs = torch.sigmoid(torch.cat([segmenter.model(batch[i:i + chunk]) for i in range(0, len(batch), chunk)]))
    probs = probs.float().cpu().numpy()  # (N, 2, S, S)
    identity = probs[0]
    maps = []
    for p, t in zip(probs, transforms, strict=True):
        chans = []
        for c in range(2):
            u, valid = undo(p[c], t)
            chans.append(np.where(valid, u, identity[c]))
        maps.append(np.stack(chans))
    maps = np.stack(maps)  # (N, 2, S, S)
    ctrs = [measure(m, (w, h)).ctr for m in maps]
    vals = np.array([v for v in ctrs if v is not None], dtype=float)
    heart = maps[:, 0] >= 0.5
    union, inter = heart.any(0), heart.all(0)
    std = maps.std(0)
    return HeartTTAResult(
        ctr_passes=ctrs, ctr_mean=float(vals.mean()) if len(vals) else None,
        ctr_sd=float(vals.std(ddof=1)) if len(vals) > 1 else None,
        disagreement_fraction=float((union & ~inter).sum() / union.sum()) if union.any() else 0.0,
        std_map=np.stack([cv2.resize(s, (w, h), interpolation=cv2.INTER_LINEAR) for s in std]).astype(np.float32),
        n_passes=len(transforms),
    )


def heart_reliability_reasons(r: HeartTTAResult, cal: dict | None) -> list[str]:
    """Plain-language reasons for a 'low reliability' flag; thresholds come from the validation split."""
    if cal is None:
        return []
    t_sd, t_dis = cal["thresholds"]["ctr_sd"], cal["thresholds"]["disagreement_fraction"]
    reasons = []
    if r.ctr_sd is not None and r.ctr_sd > t_sd:
        reasons.append(f"CTR varies across {r.n_passes} augmented passes (SD {r.ctr_sd:.3f} > {t_sd:.3f}).")
    if r.disagreement_fraction > t_dis:
        reasons.append(f"Augmented passes disagree on {r.disagreement_fraction:.1%} of the heart region "
                       f"(> {t_dis:.1%}).")
    if any(v is None for v in r.ctr_passes) and r.ctr_mean is not None:
        reasons.append("The heart or thorax could not be found in some augmented passes.")
    return reasons
