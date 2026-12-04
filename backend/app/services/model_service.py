"""Wraps the U-Net segmenter: loaded once at startup, turns a prediction into an API response."""
from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import cv2
import numpy as np

from backend.app.core.config import REPO_ROOT, Settings
from backend.app.schemas.prediction import (
    EllipseParams,
    GrowthAssessment,
    ModelInfo,
    PlaneCheck,
    PredictionResponse,
    Quality,
    Uncertainty,
)
from backend.app.services.image_service import png_base64
from ml import intergrowth
from ml.inference import Prediction, Segmenter
from ml.planes import PlaneClassifier, PlaneResult
from ml.routing import load_routing_calibration
from ml.uncertainty import load_calibration, reliability_reasons, tta_predict, uncertainty_overlay

log = logging.getLogger("carmentaai.model")
TEST_METRICS_PATH = REPO_ROOT / "outputs" / "test_metrics.json"
PLANE_METRICS_PATH = REPO_ROOT / "outputs" / "plane_metrics.json"
UNCERTAINTY_METRICS_PATH = REPO_ROOT / "outputs" / "uncertainty_metrics.json"
RE_ACQUIRE = "HC is defined on the trans-thalamic plane; please re-acquire."

# Quality-flag thresholds (heuristics for user feedback, not clinical criteria)
LOW_CONFIDENCE = 0.85
HIGH_UNCERTAINTY = 0.05
MIN_AREA_FRACTION = 0.01
POOR_ELLIPSE_FIT = 0.10  # |mask area / ellipse area - 1|


class ModelService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.segmenter: Segmenter | None = None
        self.load_error: str | None = None
        self.planes: PlaneClassifier | None = None
        self.plane_load_error: str | None = None
        self.uncertainty_calibration: dict | None = None
        self.routing_calibration: dict | None = None

    @property
    def ready(self) -> bool:
        return self.segmenter is not None

    def load(self) -> None:
        path = Path(self.settings.checkpoint_path)
        try:
            t0 = time.perf_counter()
            self.segmenter = Segmenter(path, device=self.settings.device)
            log.info("model loaded", extra={"checkpoint": str(path), "device": str(self.segmenter.device),
                                            "seconds": round(time.perf_counter() - t0, 2)})
        except FileNotFoundError:
            self.load_error = f"Checkpoint not found: {path}"
            log.error("model not loaded", extra={"reason": self.load_error})
        except Exception as exc:  # corrupt checkpoint, CUDA problem, ...
            self.load_error = f"{type(exc).__name__}: {exc}"
            log.exception("model not loaded")
        self._load_planes()
        self.routing_calibration = load_routing_calibration()
        self.uncertainty_calibration = load_calibration()
        if self.uncertainty_calibration is None:
            log.warning("no uncertainty calibration; the low-reliability flag is disabled")

    def _load_planes(self) -> None:
        """The plane gate is optional: without it /predict still measures and says the check was unavailable."""
        path = Path(self.settings.plane_checkpoint_path)
        try:
            self.planes = PlaneClassifier(path, device=self.settings.device)
            log.info("plane classifier loaded", extra={"checkpoint": str(path),
                                                       "threshold": round(self.planes.threshold, 4)})
        except FileNotFoundError:
            self.plane_load_error = f"Plane checkpoint not found: {path}"
            log.warning("plane classifier not loaded", extra={"reason": self.plane_load_error})
        except Exception as exc:
            self.plane_load_error = f"{type(exc).__name__}: {exc}"
            log.exception("plane classifier not loaded")

    def info(self) -> ModelInfo:
        seg = self.segmenter
        test_metrics = None
        if TEST_METRICS_PATH.is_file():
            test_metrics = json.loads(TEST_METRICS_PATH.read_text())
        return ModelInfo(
            name="CarmentaAI HC18 U-Net",
            architecture=seg.meta.get("architecture", "UNet"),
            input_size=seg.image_size,
            device=str(seg.device),
            checkpoint_epoch=seg.meta.get("epoch"),
            validation_dice=seg.meta.get("best_val_dice"),
            test_metrics=test_metrics,
            training_data="HC18 grand challenge training set (van den Heuvel et al., 2018), group-level split",
            intended_use="Fetal head segmentation and head-circumference measurement on 2-D ultrasound "
                         "trans-thalamic plane images, for research and teaching only.",
            plane_classifier=self._plane_info(),
            uncertainty=self._uncertainty_info(),
        )

    def _uncertainty_info(self) -> dict | None:
        cal = self.uncertainty_calibration
        if cal is None:
            return None
        info = {"n_passes": len(cal["transforms"]), "transforms": cal["transforms"], "thresholds": cal["thresholds"],
                "rule": cal["rule"], "primary_hc": cal["primary_hc"], "test_metrics": None}
        if UNCERTAINTY_METRICS_PATH.is_file():
            m = json.loads(UNCERTAINTY_METRICS_PATH.read_text())
            info["test_metrics"] = {"n": m["n"], "spearman": m["spearman"], "flag": m["flag"],
                                    "hc_mae_mm": m["hc_mae_mm"]}
        return info

    def _plane_info(self) -> dict | None:
        if self.planes is None:
            return None
        meta = self.planes.meta
        info = {
            "architecture": meta.get("architecture"), "checkpoint_epoch": meta.get("epoch"),
            "planes": meta.get("planes"), "subplanes": meta.get("subplanes"),
            "temperature_plane": meta.get("temperature_plane"),
            "temperature_subplane": meta.get("temperature_subplane"),
            "tt_threshold": self.planes.threshold, "threshold_rule": meta.get("threshold_rule"),
            "training_data": "FETAL_PLANES_DB (Burgos-Artizzu et al., 2020), official train set split by patient",
            "test_metrics": None,
        }
        if PLANE_METRICS_PATH.is_file():
            m = json.loads(PLANE_METRICS_PATH.read_text())
            info["test_metrics"] = {
                "plane_accuracy": m["plane"]["accuracy"], "plane_macro_f1": m["plane"]["macro_f1"],
                "subplane_accuracy": m["brain_subplane"]["accuracy"],
                "subplane_macro_f1": m["brain_subplane"]["macro_f1"],
                "plane_ece_before": m["plane"]["calibration"]["ece_before"],
                "plane_ece_after": m["plane"]["calibration"]["ece_after"],
                "gate": m["gate"], "hc18_acceptance": m["hc18_acceptance"],
            }
        return info

    def classify(self, gray: np.ndarray) -> PlaneResult | None:
        """Raw calibrated plane-classifier output (None when the classifier is not loaded)."""
        return None if self.planes is None else self.planes.check(gray)

    def plane_check(self, gray: np.ndarray, override: bool = False, result: PlaneResult | None = None) -> PlaneCheck:
        """Run the standard-plane classifier (or reuse ``result``) and turn its result into the API block."""
        if self.planes is None:
            return PlaneCheck(status="unavailable", message="Plane classifier not loaded; plane check skipped.")
        r = result or self.planes.check(gray)
        return PlaneCheck(
            status="pass" if r.passed else "warn", plane=r.plane, plane_confidence=round(r.plane_confidence, 4),
            brain_subplane=r.brain_subplane,
            brain_subplane_confidence=None if r.brain_subplane_confidence is None
            else round(r.brain_subplane_confidence, 4),
            tt_probability=round(r.tt_probability, 4), threshold=round(r.threshold, 4),
            plane_probabilities={k: round(v, 4) for k, v in r.plane_probabilities.items()},
            subplane_probabilities={k: round(v, 4) for k, v in r.subplane_probabilities.items()},
            overridden=override and not r.passed, message=self._plane_message(r, override),
            model_version=f"planes-effnetb0-epoch{self.planes.meta.get('epoch')}",
        )

    @staticmethod
    def _plane_message(r: PlaneResult, override: bool) -> str:
        if r.passed:
            return f"Trans-thalamic plane confirmed (P = {r.tt_probability:.2f})."
        if r.plane != "Fetal brain":
            what = "a non-fetal (other)" if r.plane == "Other" else f"a {r.plane.lower()}"
            msg = f"This looks like {what} image ({r.plane_confidence:.0%}), not a fetal brain. "
        elif r.brain_subplane != "Trans-thalamic":
            msg = f"This looks like a {r.brain_subplane.lower()} brain plane, not trans-thalamic. "
        else:
            msg = (f"Trans-thalamic plane not confirmed with enough confidence "
                   f"(P = {r.tt_probability:.2f} < {r.threshold:.2f}). ")
        msg += RE_ACQUIRE
        if override:
            msg += " Measured anyway because override_plane_check was set."
        return msg

    def predict(self, gray: np.ndarray, pixel_size_mm: float | None,
                gestational_age_weeks: float | None = None, override_plane_check: bool = False,
                uncertainty: bool = True, plane_result: PlaneResult | None = None) -> PredictionResponse:
        t0 = time.perf_counter()
        plane = self.plane_check(gray, override_plane_check, plane_result)
        withheld = plane.status == "warn" and not override_plane_check
        pred = self.segmenter.predict(gray, pixel_size_mm)
        if withheld:  # still segment (to show the outline) but do not report a measurement on the wrong plane
            pred.hc_mm = None
        unc, unc_png = None, None
        if uncertainty:
            unc, unc_png = self._uncertainty(gray, pixel_size_mm, withheld)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        h, w = gray.shape
        area_px = int(pred.mask.sum())
        e = pred.ellipse
        ellipse = None
        if e is not None:
            ellipse = EllipseParams(
                center_x_px=round(e.cx, 2), center_y_px=round(e.cy, 2),
                semi_major_px=round(e.semi_major, 2), semi_minor_px=round(e.semi_minor, 2),
                angle_deg=round(e.angle_deg, 2),
                semi_major_mm=round(e.semi_major * pixel_size_mm, 2) if pixel_size_mm and not withheld else None,
                semi_minor_mm=round(e.semi_minor * pixel_size_mm, 2) if pixel_size_mm and not withheld else None,
            )
        quality = self._quality(pred, pixel_size_mm, gestational_age_weeks)
        if unc is not None and unc.low_reliability:
            quality.flags.insert(0, "Low reliability, re-scan recommended: " + " ".join(unc.reasons))
        if withheld:
            quality.flags.insert(0, "Measurement withheld: the plane check did not confirm a trans-thalamic plane. "
                                    "Resend with override_plane_check=true to measure anyway.")
        response = PredictionResponse(
            image_width=w, image_height=h, pixel_size_mm=pixel_size_mm,
            plane_check=plane, measurement_withheld=withheld,
            head_detected=e is not None,
            head_circumference_mm=round(pred.hc_mm, 2) if pred.hc_mm is not None else None,
            head_area_mm2=round(area_px * pixel_size_mm ** 2, 1) if (pixel_size_mm and area_px and not withheld)
            else None,
            head_area_px=area_px,
            ellipse=ellipse,
            quality=quality,
            uncertainty=unc,
            uncertainty_png_base64=unc_png,
            growth=self._growth(pred.hc_mm, gestational_age_weeks),
            mask_png_base64=png_base64((pred.mask * 255).astype(np.uint8)),
            overlay_png_base64=png_base64(self._overlay(gray, pred)),
            inference_ms=round(elapsed_ms, 1),
            model_version=f"hc18-unet-epoch{self.segmenter.meta.get('epoch')}",
        )
        log.info("prediction", extra={"width": w, "height": h, "head_detected": response.head_detected,
                                      "plane_status": plane.status, "withheld": withheld,
                                      "hc_mm": response.head_circumference_mm, "ms": response.inference_ms})
        return response

    def _uncertainty(self, gray: np.ndarray, pixel_size_mm: float | None,
                     withheld: bool) -> tuple[Uncertainty, str]:
        t0 = time.perf_counter()
        r = tta_predict(self.segmenter, gray, pixel_size_mm)
        cal = self.uncertainty_calibration
        reasons = reliability_reasons(r, cal)

        def mm(v: float | None) -> float | None:
            return None if (v is None or withheld) else round(v, 2)

        u = Uncertainty(
            n_passes=r.n_passes, hc_mean_mm=mm(r.hc_mean_mm), hc_sd_mm=mm(r.hc_sd_mm),
            hc_cv_percent=None if (r.hc_cv_percent is None or withheld) else round(r.hc_cv_percent, 3),
            hc_passes_mm=[] if withheld else [mm(v) for v in r.hc_passes_mm],
            disagreement_fraction=round(r.disagreement_fraction, 4), low_reliability=bool(reasons), reasons=reasons,
            thresholds=None if cal is None else cal["thresholds"],
            tta_ms=round((time.perf_counter() - t0) * 1000, 1),
        )
        return u, png_base64(uncertainty_overlay(gray, r.std_map))

    @staticmethod
    def _growth(hc_mm: float | None, ga_weeks: float | None) -> GrowthAssessment | None:
        """Compare HC with the INTERGROWTH-21st standard (needs both HC and gestational age)."""
        if hc_mm is None or ga_weeks is None:
            return None
        a = intergrowth.assess_hc(hc_mm, ga_weeks)
        return GrowthAssessment(
            gestational_age_weeks=round(ga_weeks, 3), z_score=round(a.z_score, 2), centile=round(a.centile, 1),
            median_mm=round(a.median_mm, 1), p3_mm=round(a.p3_mm, 1), p97_mm=round(a.p97_mm, 1),
            within_p3_p97=a.within_p3_p97, reference=intergrowth.REFERENCE,
        )

    @staticmethod
    def _quality(pred: Prediction, pixel_size_mm: float | None, ga_weeks: float | None = None) -> Quality:
        mask = pred.mask
        h, w = mask.shape
        area = int(mask.sum())
        touches = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
        fit_ratio = None
        if pred.ellipse is not None:
            ellipse_area = math.pi * pred.ellipse.semi_major * pred.ellipse.semi_minor
            fit_ratio = round(area / ellipse_area, 3) if ellipse_area > 0 else None
        flags = []
        if pred.ellipse is None:
            flags.append("No fetal head region was detected.")
        else:
            if area / (h * w) < MIN_AREA_FRACTION:
                flags.append("Detected head region is very small; check that the image shows a fetal head.")
            if pred.mean_confidence < LOW_CONFIDENCE:
                flags.append("Low model confidence; the segmentation may be unreliable.")
            if pred.uncertain_fraction > HIGH_UNCERTAINTY:
                flags.append("Uncertain boundary; the head outline may be unclear.")
            if touches:
                flags.append("Head touches the image border; it may be cut off and HC underestimated.")
            if fit_ratio is not None and abs(fit_ratio - 1) > POOR_ELLIPSE_FIT:
                flags.append("Segmented shape is not elliptical; HC may be inaccurate.")
        if pixel_size_mm is None:
            flags.append("No pixel spacing given; HC is reported only when pixel size (mm) is provided.")
            if ga_weeks is not None:
                flags.append("Gestational age was given, but the centile needs HC in mm (pixel spacing).")
        return Quality(mean_confidence=round(pred.mean_confidence, 4),
                       uncertain_fraction=round(pred.uncertain_fraction, 4),
                       mask_area_fraction=round(area / (h * w), 4), touches_border=touches,
                       ellipse_fit_ratio=fit_ratio, flags=flags)

    @staticmethod
    def _overlay(gray: np.ndarray, pred: Prediction) -> np.ndarray:
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        tint = rgb.copy()
        tint[pred.mask > 0] = (16, 185, 129)
        rgb = cv2.addWeighted(rgb, 0.65, tint, 0.35, 0)
        if pred.ellipse is not None:
            e = pred.ellipse
            thickness = max(2, round(max(gray.shape) / 300))
            cv2.ellipse(rgb, ((e.cx, e.cy), (2 * e.semi_major, 2 * e.semi_minor), e.angle_deg),
                        (250, 204, 21), thickness, cv2.LINE_AA)
        return rgb
