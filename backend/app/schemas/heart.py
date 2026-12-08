"""Response models for the fetal heart pipeline and the auto-routing endpoint."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from backend.app.schemas.prediction import DISCLAIMER, PlaneCheck, PredictionResponse

CTR_DEFINITION = ("Cardiothoracic diameter ratio as defined by the FOCUS dataset: minor axis of the ellipse fitted to "
                  "the heart / minor axis of the ellipse fitted to the thorax (four-chamber view).")
REFERENCE_NOTE = ("Diameter ratio: no gestational-age-matched reference applied, reported for information only. "
                  "Area ratio: ASE 2023 fetal echocardiography guideline (Moon-Grady et al., J Am Soc Echocardiogr "
                  "36:679-723, Table 3) gives normal < 0.34; >= 0.34 on a reliable measurement -> review recommended "
                  "(rule R3). Detecting congenital heart disease from images is Phase-2.")


class StructureEllipse(BaseModel):
    center_x_px: float
    center_y_px: float
    semi_major_px: float
    semi_minor_px: float
    angle_deg: float


class HeartUncertainty(BaseModel):
    """Test-time augmentation (same 8 transforms as the head pipeline), each transform undone before combining."""

    n_passes: int
    ctr_mean: float | None = Field(description="Mean CTR over the passes")
    ctr_sd: float | None = Field(description="SD of the CTR over the passes; reported as CTR +- SD")
    ctr_passes: list[float | None] = Field(default_factory=list)
    disagreement_fraction: float = Field(description="Heart pixels where the pass masks disagree / their union")
    low_reliability: bool = Field(description="CTR SD or disagreement above its validation-chosen threshold")
    reasons: list[str] = Field(default_factory=list)
    thresholds: dict[str, float] | None = Field(
        default=None, description="From outputs/heart_uncertainty_calibration.json")
    tta_ms: float


class HeartPrediction(BaseModel):
    image_width: int
    image_height: int
    heart_detected: bool
    thorax_detected: bool
    ctr: float | None = Field(description="Primary cardiothoracic ratio (TTA mean if uncertainty ran and the "
                                          "validation split preferred it, otherwise the single pass)")
    ctr_single_pass: float | None = Field(description="CTR from the single, un-augmented pass")
    ctr_source: Literal["single_pass", "tta_mean"]
    ctar: float | None = Field(description="Cardiothoracic area ratio (heart / thorax ellipse area), single pass")
    ctr_definition: str = CTR_DEFINITION
    reference_range: str = REFERENCE_NOTE
    cardiac_ellipse: StructureEllipse | None
    thorax_ellipse: StructureEllipse | None
    heart_inside_thorax: float = Field(description="Fraction of the heart region that lies inside the thorax region")
    mean_confidence: float = Field(description="Mean probability inside the two predicted regions (0-1)")
    flags: list[str] = Field(description="Human-readable warnings (heuristics, not clinical criteria)")
    uncertainty: HeartUncertainty | None = None
    uncertainty_png_base64: str | None = Field(default=None, description="Heart-region uncertainty heat map, PNG")
    overlay_png_base64: str = Field(description="Heart (red) and thorax (green) regions with fitted ellipses, PNG")
    inference_ms: float
    model_version: str
    disclaimer: str = DISCLAIMER


class Routing(BaseModel):
    """What the image shows, decided from the calibrated plane classifier (or the user's explicit choice)."""

    analysis_type: Literal["heart", "head", "rejected"]
    detected: Literal["heart", "head", "rejected", "unavailable"] = Field(
        description="What automatic detection chose; 'unavailable' when the plane classifier is not loaded")
    requested: Literal["auto", "heart", "head"]
    overridden: bool = Field(description="The user's choice differs from automatic detection")
    p_thorax: float | None = None
    tt_probability: float | None = None
    heart_threshold: float | None = Field(default=None, description="Chosen on validation (thorax recall >= 95 %)")
    tt_threshold: float | None = None
    message: str


class AnalyzeResponse(BaseModel):
    routing: Routing
    plane_check: PlaneCheck
    heart: HeartPrediction | None = Field(default=None, description="Present when analysis_type is heart")
    head: PredictionResponse | None = Field(default=None, description="Present when analysis_type is head")
    disclaimer: str = DISCLAIMER
