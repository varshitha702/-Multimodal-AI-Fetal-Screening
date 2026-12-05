"""Wraps the heart/thorax U-Net: loaded once at startup, turns a measurement into an API response."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from backend.app.core.config import REPO_ROOT, Settings
from backend.app.schemas.heart import HeartPrediction, HeartUncertainty, StructureEllipse
from backend.app.services.image_service import png_base64
from ml.geometry import EllipseFit
from ml.heart import (
    HeartMeasurement,
    HeartSegmenter,
    heart_reliability_reasons,
    heart_tta,
)
from ml.uncertainty import uncertainty_overlay

log = logging.getLogger("carmentaai.heart")
HEART_METRICS_PATH = REPO_ROOT / "outputs" / "heart_test_metrics.json"
HEART_UNCERTAINTY_METRICS_PATH = REPO_ROOT / "outputs" / "heart_uncertainty_metrics.json"
HEART_CALIBRATION_PATH = REPO_ROOT / "outputs" / "heart_uncertainty_calibration.json"
LOW_CONFIDENCE = 0.85      # same heuristic as the head pipeline
HEART_OUTSIDE_THORAX = 0.9  # heart region should lie inside the thorax region
RED, GREEN = (230, 60, 60), (40, 200, 90)


def _ellipse(e: EllipseFit | None) -> StructureEllipse | None:
    if e is None:
        return None
    return StructureEllipse(center_x_px=round(e.cx, 2), center_y_px=round(e.cy, 2),
                            semi_major_px=round(e.semi_major, 2), semi_minor_px=round(e.semi_minor, 2),
                            angle_deg=round(e.angle_deg, 2))


class HeartService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.segmenter: HeartSegmenter | None = None
        self.load_error: str | None = None
        self.calibration: dict | None = None

    @property
    def ready(self) -> bool:
        return self.segmenter is not None

    def load(self) -> None:
        path = Path(self.settings.heart_checkpoint_path)
        try:
            self.segmenter = HeartSegmenter(path, device=self.settings.device)
            log.info("heart model loaded", extra={"checkpoint": str(path), "device": str(self.segmenter.device)})
        except FileNotFoundError:
            self.load_error = f"Heart checkpoint not found: {path}"
            log.warning("heart model not loaded", extra={"reason": self.load_error})
        except Exception as exc:
            self.load_error = f"{type(exc).__name__}: {exc}"
            log.exception("heart model not loaded")
        self.calibration = json.loads(HEART_CALIBRATION_PATH.read_text()) if HEART_CALIBRATION_PATH.is_file() else None

    def info(self) -> dict | None:
        if self.segmenter is None:
            return None
        meta = self.segmenter.meta
        info = {"architecture": meta.get("architecture"), "channels": meta.get("channels"),
                "input_size": self.segmenter.image_size, "checkpoint_epoch": meta.get("epoch"),
                "validation_dice": meta.get("val_dice"),
                "training_data": "FOCUS four-chamber dataset (Zenodo 14597550), patient-disjoint split",
                "ctr_definition": HeartPrediction.model_fields["ctr_definition"].default,
                "reference_range": HeartPrediction.model_fields["reference_range"].default,
                "test_metrics": None, "uncertainty": None}
        if HEART_METRICS_PATH.is_file():
            m = json.loads(HEART_METRICS_PATH.read_text())
            info["test_metrics"] = {"n": m["images"], "dice_cardiac": m["structures"]["cardiac"]["dice"]["mean"],
                                    "dice_thorax": m["structures"]["thorax"]["dice"]["mean"],
                                    "ctr_mae": m["ctr"]["mae"], "ctr_bias": m["ctr"]["bias"],
                                    "p_ctr_percent": m["ctr"]["p_ctr_percent"]}
        if self.calibration and HEART_UNCERTAINTY_METRICS_PATH.is_file():
            u = json.loads(HEART_UNCERTAINTY_METRICS_PATH.read_text())
            info["uncertainty"] = {"thresholds": self.calibration["thresholds"], "rule": self.calibration["rule"],
                                   "primary_ctr": self.calibration["primary_ctr"], "test_flag": u["flag"],
                                   "test_spearman": u["spearman"]}
        return info

    def predict(self, gray: np.ndarray, uncertainty: bool = True) -> HeartPrediction:
        t0 = time.perf_counter()
        m = self.segmenter.predict(gray)
        h, w = gray.shape
        unc, unc_png, ctr, source = None, None, m.ctr, "single_pass"
        if uncertainty:
            t1 = time.perf_counter()
            r = heart_tta(self.segmenter, gray)
            reasons = heart_reliability_reasons(r, self.calibration)
            unc = HeartUncertainty(
                n_passes=r.n_passes, ctr_mean=None if r.ctr_mean is None else round(r.ctr_mean, 4),
                ctr_sd=None if r.ctr_sd is None else round(r.ctr_sd, 4),
                ctr_passes=[None if v is None else round(v, 4) for v in r.ctr_passes],
                disagreement_fraction=round(r.disagreement_fraction, 4), low_reliability=bool(reasons),
                reasons=reasons, thresholds=None if self.calibration is None else self.calibration["thresholds"],
                tta_ms=round((time.perf_counter() - t1) * 1000, 1))
            unc_png = png_base64(uncertainty_overlay(gray, r.std_map[0]))
            if self.calibration and self.calibration.get("primary_ctr") == "tta_mean" and r.ctr_mean is not None:
                ctr, source = r.ctr_mean, "tta_mean"
        flags = self._flags(m, gray.shape)
        if unc is not None and unc.low_reliability:
            flags.insert(0, "Low reliability, re-scan recommended: " + " ".join(unc.reasons))
        resp = HeartPrediction(
            image_width=w, image_height=h, heart_detected=m.cardiac is not None,
            thorax_detected=m.thorax is not None, ctr=None if ctr is None else round(ctr, 4),
            ctr_single_pass=None if m.ctr is None else round(m.ctr, 4), ctr_source=source,
            ctar=None if m.ctar is None else round(m.ctar, 4),
            cardiac_ellipse=_ellipse(m.cardiac), thorax_ellipse=_ellipse(m.thorax),
            heart_inside_thorax=round(m.heart_inside_thorax, 4), mean_confidence=round(m.confidence, 4),
            flags=flags, uncertainty=unc, uncertainty_png_base64=unc_png,
            overlay_png_base64=png_base64(self._overlay(gray, m)),
            inference_ms=round((time.perf_counter() - t0) * 1000, 1),
            model_version=f"focus-heart-unet-epoch{self.segmenter.meta.get('epoch')}",
        )
        log.info("heart prediction", extra={"width": w, "height": h, "ctr": resp.ctr, "ms": resp.inference_ms})
        return resp

    @staticmethod
    def _flags(m: HeartMeasurement, shape: tuple[int, int]) -> list[str]:
        flags = []
        if m.cardiac is None:
            flags.append("No heart region was detected; no ratio is reported.")
        if m.thorax is None:
            flags.append("No thorax region was detected; no ratio is reported.")
        if m.cardiac is not None and m.thorax is not None:
            if m.heart_inside_thorax < HEART_OUTSIDE_THORAX:
                flags.append("The heart region is not inside the thorax region; check the image and segmentation.")
            if m.confidence < LOW_CONFIDENCE:
                flags.append("Low model confidence; the segmentation may be unreliable.")
            t = m.masks[1]
            if t[0].any() or t[-1].any() or t[:, 0].any() or t[:, -1].any():
                flags.append("The thorax touches the image border; it may be cut off and the ratio overestimated.")
        return flags

    @staticmethod
    def _overlay(gray: np.ndarray, m: HeartMeasurement) -> np.ndarray:
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        thickness = max(2, round(max(gray.shape) / 300))
        for mask, fit, col in ((m.masks[1], m.thorax, GREEN), (m.masks[0], m.cardiac, RED)):
            tint = rgb.copy()
            tint[mask > 0] = col
            rgb = cv2.addWeighted(rgb, 0.72, tint, 0.28, 0)
            if fit is not None:
                cv2.ellipse(rgb, ((fit.cx, fit.cy), (2 * fit.semi_major, 2 * fit.semi_minor), fit.angle_deg),
                            col, thickness, cv2.LINE_AA)
        return rgb
