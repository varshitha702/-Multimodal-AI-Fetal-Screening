"""Fetal heart endpoint and the auto-routing analysis endpoint (heart first, head as one part)."""
from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool

from backend.app.api.deps import get_heart_service, get_model_service, get_settings_dep, require_heart
from backend.app.api.v1.routes import ERRORS
from backend.app.core.config import Settings
from backend.app.core.errors import ModelNotLoadedError
from backend.app.schemas.heart import AnalyzeResponse, HeartPrediction, Routing
from backend.app.services import image_service
from backend.app.services.heart_service import HeartService
from backend.app.services.model_service import ModelService
from ml import intergrowth
from ml.routing import route

router = APIRouter(prefix="/api/v1")

UNCERTAINTY_FORM = Form(description="Run test-time augmentation (8 passes) for +- SD and the low-reliability flag. "
                                    "Set false for a faster single-pass result.")


@router.post("/heart/predict", response_model=HeartPrediction, tags=["heart"], responses=ERRORS)
async def heart_predict(
    heart: Annotated[HeartService, Depends(require_heart)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    file: Annotated[UploadFile, File(description="Four-chamber ultrasound image (PNG or JPEG, max 10 MB)")],
    uncertainty: Annotated[bool, UNCERTAINTY_FORM] = True,
) -> HeartPrediction:
    """Segment the fetal heart and thorax on a four-chamber view and measure the cardiothoracic ratio (CTR).

    No routing: the image is assumed to be a four-chamber view (use ``/analyze`` for automatic detection).
    CTR needs no pixel spacing. No reference range is applied (see ``reference_range``).
    """
    image_service.check_declared_type(file, settings)
    data = await image_service.read_limited(file, settings.max_upload_bytes)
    gray = image_service.decode_grayscale(data, settings)
    return await run_in_threadpool(heart.predict, gray, uncertainty)


def _analyze(service: ModelService, heart: HeartService, gray, requested: str, pixel_size_mm, ga_weeks,
             uncertainty: bool) -> AnalyzeResponse:
    result = service.classify(gray)
    cal = service.routing_calibration
    if result is None or cal is None:
        why = "Plane classifier not loaded" if result is None else "Routing calibration missing"
        analysis = requested if requested != "auto" else "rejected"
        routing = Routing(analysis_type=analysis, detected="unavailable", requested=requested,
                          overridden=requested != "auto",
                          message=f"{why}: automatic detection is unavailable; "
                                  + (f"analysed as {requested} because you chose it." if requested != "auto"
                                     else "choose heart or head explicitly."))
    else:
        d = route(result.plane_probabilities, result.tt_probability, result.threshold, cal["heart_threshold"],
                  requested)
        routing = Routing(analysis_type=d.analysis_type, detected=d.detected, requested=requested,
                          overridden=d.overridden, p_thorax=round(d.p_thorax, 4),
                          tt_probability=round(d.tt_probability, 4), heart_threshold=round(d.heart_threshold, 4),
                          tt_threshold=round(d.tt_threshold, 4), message=d.message)
    override_head = requested == "head"  # an explicit "this is a head image" also overrides the TT gate
    plane = service.plane_check(gray, override_head, result)
    out = AnalyzeResponse(routing=routing, plane_check=plane)
    if routing.analysis_type == "heart":
        if not heart.ready:
            raise ModelNotLoadedError(f"Heart model is not loaded. {heart.load_error or ''}".strip())
        out.heart = heart.predict(gray, uncertainty)
    elif routing.analysis_type == "head":
        if not service.ready:
            raise ModelNotLoadedError(f"Model is not loaded. {service.load_error or ''}".strip())
        out.head = service.predict(gray, pixel_size_mm, ga_weeks, override_head, uncertainty, result)
    return out


@router.post("/analyze", response_model=AnalyzeResponse, tags=["heart"], responses=ERRORS)
async def analyze(
    service: Annotated[ModelService, Depends(get_model_service)],
    heart: Annotated[HeartService, Depends(get_heart_service)],
    settings: Annotated[Settings, Depends(get_settings_dep)],
    file: Annotated[UploadFile, File(description="Any fetal ultrasound image (PNG or JPEG, max 10 MB)")],
    analysis: Annotated[Literal["auto", "heart", "head"], Form(
        description="auto: detect what the image shows; heart / head: the user's explicit choice "
                    "(overrides detection, and for head also the trans-thalamic gate).")] = "auto",
    pixel_size_mm: Annotated[float | None, Form(
        gt=0, le=1.0, description="Head images only: pixel spacing (mm/pixel), needed for HC in mm.")] = None,
    gestational_age_weeks: Annotated[float | None, Form(
        ge=intergrowth.GA_MIN_WEEKS, le=intergrowth.GA_MAX_WEEKS,
        description="Head images only: gestational age (14-40 weeks) for the INTERGROWTH-21st centile.")] = None,
    uncertainty: Annotated[bool, UNCERTAINTY_FORM] = True,
) -> AnalyzeResponse:
    """What does this image show? Routes it and runs the matching pipeline.

    Heart (thorax / four-chamber view) -> heart pipeline (CTR); trans-thalamic head -> head pipeline (HC, centile);
    anything else -> ``rejected`` with a re-acquire message. The decision uses the calibrated plane classifier
    (heart threshold chosen on validation, see ``outputs/routing_calibration.json``).
    """
    image_service.check_declared_type(file, settings)
    data = await image_service.read_limited(file, settings.max_upload_bytes)
    gray = image_service.decode_grayscale(data, settings)
    return await run_in_threadpool(_analyze, service, heart, gray, analysis, pixel_size_mm, gestational_age_weeks,
                                   uncertainty)
