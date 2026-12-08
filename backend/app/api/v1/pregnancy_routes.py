"""Pregnancy tool endpoints (Brief 4, M6c): demo login, patients, visits, per-module uploads, alerts, timeline and
the parent view. Rules: `ml/alerts.py` (ADR-0012); storage: `backend/app/db`. All endpoints except the demo login
need the demo bearer token; everything except the parent view needs the doctor role.
Academic research prototype, not a medical device.
"""
from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.api.deps import (
    current_user,
    get_db,
    get_heart_service,
    get_model_service,
    get_settings_dep,
    require_doctor,
    require_maternal,
)
from backend.app.api.v1.heart_routes import UNCERTAINTY_FORM, _analyze
from backend.app.core.auth import DemoUser, make_token
from backend.app.core.config import Settings
from backend.app.core.errors import ConflictError, ForbiddenError, NotFoundError, UnprocessableError
from backend.app.db.alert_sync import sorted_visits, sync_alerts, to_alert_input
from backend.app.db.models import Alert, ModuleResult, Patient, Visit, utcnow
from backend.app.schemas.prediction import ErrorResponse
from backend.app.schemas.pregnancy import (
    AlertOut,
    EvaluationOut,
    LoginRequest,
    LoginResponse,
    MaternalVitals,
    MeResponse,
    ModuleResultOut,
    ParentView,
    ParentVisit,
    PatientCreate,
    PatientDetail,
    PatientSummary,
    Series,
    SeriesPoint,
    TimelineResponse,
    UploadResponse,
    VisitCreate,
    VisitOut,
)
from backend.app.services import image_service, recordings
from backend.app.services.heart_service import HeartService
from backend.app.services.maternal_service import MaternalService
from backend.app.services.model_service import ModelService
from ml.alerts import FHR_NORMAL_BPM, LEVELS, MIN_RECORDING_COVERAGE, MODULE_NAMES, MODULE_ORDER, PARENT_WHAT, evaluate
from ml.fusion import CTAR_NORMAL_BELOW
from ml.gestation import ga_days, ga_label, resolve_dates, trimester
from ml.intergrowth import GA_MAX_WEEKS, GA_MIN_WEEKS

router = APIRouter(prefix="/api/v1")
Doctor = Annotated[DemoUser, Depends(require_doctor)]
DB = Annotated[Session, Depends(get_db)]


def _err(*codes: int) -> dict:
    desc = {400: "Invalid recording or dates", 401: "No or invalid demo token", 403: "Wrong role or patient",
            404: "Not found", 409: "Alert already resolved", 413: "File too large",
            415: "Unsupported image type", 422: "Validation error / image not recognised",
            503: "Model not loaded"}
    return {c: {"model": ErrorResponse, "description": desc[c]} for c in codes}


AUTH = _err(401, 403)


# ---------------------------------------------------------------- helpers
def _today() -> date:
    return date.today()


def _ga_today(p: Patient) -> int | None:
    try:
        return ga_days(p.lmp, _today())
    except ValueError:
        return None


def _patient(db: Session, patient_id: int) -> Patient:
    p = db.get(Patient, patient_id)
    if p is None:
        raise NotFoundError(f"Patient {patient_id} not found")
    return p


def _visit(db: Session, visit_id: int) -> Visit:
    v = db.get(Visit, visit_id)
    if v is None:
        raise NotFoundError(f"Visit {visit_id} not found")
    return v


def _alert_key(a: Alert):
    return (-LEVELS.index(a.level), MODULE_ORDER.index(a.module), int(a.rule[1:]), a.id)


def _summary(p: Patient) -> PatientSummary:
    g = _ga_today(p)
    open_ = [a for a in p.alerts if a.status == "open"]
    top = max((LEVELS.index(a.level) for a in open_), default=None)
    visits = sorted_visits(p)
    return PatientSummary(id=p.id, display_name=p.display_name, lmp=p.lmp, edd=p.edd, is_demo=p.is_demo,
                          demo_note=p.demo_note, ga_days_today=g, ga_label_today=None if g is None else ga_label(g),
                          visits=len(visits), last_visit_date=visits[-1].visit_date if visits else None,
                          open_alerts=len(open_), highest_open_level=None if top is None else LEVELS[top])


def _visit_out(v: Visit) -> VisitOut:
    done = {r.module for r in v.results}
    results = sorted(v.results, key=lambda r: MODULE_ORDER.index(r.module))
    return VisitOut(id=v.id, patient_id=v.patient_id, visit_date=v.visit_date, ga_days=v.ga_days,
                    ga_label=ga_label(v.ga_days), trimester=trimester(v.ga_days), note=v.note,
                    results=[ModuleResultOut.model_validate(r) for r in results],
                    not_done=[MODULE_NAMES[m] for m in MODULE_ORDER if m not in done])


def _evaluation(p: Patient) -> EvaluationOut:
    ev = evaluate(to_alert_input(sorted_visits(p)))
    active = sorted((a for a in p.alerts if a.status != "resolved"), key=_alert_key)
    return EvaluationOut(level=ev.level, alerts=[AlertOut.model_validate(a) for a in active],
                         not_assessed=ev.not_assessed)


def _store(db: Session, visit: Visit, module: str, cols: dict, payload: dict | None, source: str) -> UploadResponse:
    """One result per module per visit: a new upload replaces the previous one. Then the alerts are re-synced."""
    for old in [r for r in visit.results if r.module == module]:
        visit.results.remove(old)
    r = ModuleResult(module=module, source=source, payload=payload, **cols)
    visit.results.append(r)
    db.flush()
    sync_alerts(db, visit.patient, visit)
    db.commit()
    db.refresh(r)
    return UploadResponse(result=ModuleResultOut.model_validate(r), evaluation=_evaluation(visit.patient))


# ---------------------------------------------------------------- auth
@router.post("/auth/demo-login", response_model=LoginResponse, tags=["pregnancy"], responses=_err(404))
def demo_login(req: LoginRequest, db: DB, settings: Annotated[Settings, Depends(get_settings_dep)]) -> LoginResponse:
    """Demo login: pick a role. **No passwords, not real authentication.** A parent token is bound to one
    patient (pregnancy) and only opens that patient's parent view."""
    if req.role == "parent":
        _patient(db, req.patient_id)
    user = DemoUser(req.role, req.patient_id if req.role == "parent" else None)
    token, exp = make_token(user, settings.demo_token_secret, settings.demo_token_hours)
    return LoginResponse(token=token, role=user.role, patient_id=user.patient_id, expires_at=exp)


@router.get("/auth/me", response_model=MeResponse, tags=["pregnancy"], responses=_err(401))
def me(user: Annotated[DemoUser, Depends(current_user)]) -> MeResponse:
    """Who the token belongs to (role, and the patient for a parent)."""
    return MeResponse(role=user.role, patient_id=user.patient_id)


# ---------------------------------------------------------------- patients and visits
@router.get("/patients", response_model=list[PatientSummary], tags=["pregnancy"], responses=AUTH)
def list_patients(_: Doctor, db: DB) -> list[PatientSummary]:
    """All patients, most urgent first: highest open alert level (Urgent > Review > Re-scan > none), then number of
    open alerts, then name."""
    out = [_summary(p) for p in db.scalars(select(Patient))]
    rank = {lv: i for i, lv in enumerate(LEVELS)}
    return sorted(out, key=lambda s: (-(rank[s.highest_open_level] + 1 if s.highest_open_level else 0),
                                      -s.open_alerts, s.display_name))


@router.post("/patients", response_model=PatientSummary, status_code=status.HTTP_201_CREATED, tags=["pregnancy"],
             responses={**AUTH, **_err(400)})
def create_patient(req: PatientCreate, _: Doctor, db: DB) -> PatientSummary:
    """New pregnancy from the LMP or the EDD (EDD = LMP + 280 days). Do not enter real patient data: this is a
    research prototype."""
    try:
        lmp, edd = resolve_dates(req.lmp, req.edd)
    except ValueError as exc:
        raise UnprocessableError(str(exc)) from exc
    if lmp > _today():
        raise UnprocessableError("The last menstrual period cannot be in the future")
    p = Patient(display_name=req.display_name, lmp=lmp, edd=edd, is_demo=False)
    db.add(p)
    db.commit()
    return _summary(p)


@router.get("/patients/{patient_id}", response_model=PatientDetail, tags=["pregnancy"], responses={**AUTH,
                                                                                                    **_err(404)})
def get_patient(patient_id: int, _: Doctor, db: DB) -> PatientDetail:
    p = _patient(db, patient_id)
    return PatientDetail(patient=_summary(p), visits=[_visit_out(v) for v in sorted_visits(p)],
                         evaluation=_evaluation(p))


@router.post("/patients/{patient_id}/visits", response_model=VisitOut, status_code=status.HTTP_201_CREATED,
             tags=["pregnancy"], responses={**AUTH, **_err(404)})
def create_visit(patient_id: int, req: VisitCreate, _: Doctor, db: DB) -> VisitOut:
    """New visit; GA is computed from the patient's LMP. Refused before the LMP, beyond 45 weeks or in the future."""
    p = _patient(db, patient_id)
    d = req.visit_date or _today()
    if d > _today():
        raise UnprocessableError("The visit date cannot be in the future")
    try:
        g = ga_days(p.lmp, d)
    except ValueError as exc:
        raise UnprocessableError(str(exc)) from exc
    v = Visit(visit_date=d, ga_days=g, note=req.note)
    p.visits.append(v)
    db.commit()
    return _visit_out(v)


@router.get("/visits/{visit_id}", response_model=VisitOut, tags=["pregnancy"], responses={**AUTH, **_err(404)})
def get_visit(visit_id: int, _: Doctor, db: DB) -> VisitOut:
    return _visit_out(_visit(db, visit_id))


# ---------------------------------------------------------------- per-module uploads
@router.post("/visits/{visit_id}/ctg", response_model=UploadResponse, tags=["pregnancy"],
             responses={**AUTH, **_err(400, 404, 413)})
async def upload_ctg(
    visit_id: int, _: Doctor, db: DB, settings: Annotated[Settings, Depends(get_settings_dep)],
    file: Annotated[UploadFile, File(description="CTG trace CSV: fhr [, uc] [, time_s]; at least 10 minutes")],
    fs_hz: Annotated[float | None, Form(description="Sample rate if there is no time column (default 4 Hz)")] = None,
) -> UploadResponse:
    """CTG trace → M1: artefact cleaning and FIGO 2015 classification (normal / suspicious / pathological / not
    assessable). Rule-based, so no model is needed."""
    v = _visit(db, visit_id)
    data = await image_service.read_limited(file, settings.max_recording_bytes)
    fhr, uc, fs = recordings.read_ctg_csv(data, fs_hz)
    cols, payload = await run_in_threadpool(recordings.analyse_ctg, fhr, uc, fs, v.ga_days / 7)
    return _store(db, v, "ctg", cols, payload, f"upload: {file.filename}")


@router.post("/visits/{visit_id}/heartbeat", response_model=UploadResponse, tags=["pregnancy"],
             responses={**AUTH, **_err(400, 404, 413)})
async def upload_heartbeat(
    visit_id: int, _: Doctor, db: DB, settings: Annotated[Settings, Depends(get_settings_dep)],
    file: Annotated[UploadFile, File(description="Abdominal ECG CSV (one column per channel) or heart-sound WAV")],
    kind: Annotated[Literal["abdominal_ecg", "pcg"], Form(description="abdominal_ecg (CSV) or pcg (WAV)")],
    fs_hz: Annotated[float | None, Form(description="Abdominal ECG only: sample rate in Hz")] = None,
) -> UploadResponse:
    """Heartbeat recording → M2: fetal heart rate per 10-s window (median reported) and the share of windows with an
    estimate. Signal processing, so no model is needed."""
    v = _visit(db, visit_id)
    data = await image_service.read_limited(file, settings.max_recording_bytes)
    cols, payload = await run_in_threadpool(recordings.analyse_heartbeat, kind, data, fs_hz)
    return _store(db, v, "heartbeat", cols, payload, f"upload: {file.filename}")


@router.post("/visits/{visit_id}/ultrasound", response_model=UploadResponse, tags=["pregnancy"],
             responses={**AUTH, **_err(400, 404, 413, 415, 422, 503)})
async def upload_ultrasound(
    visit_id: int, _: Doctor, db: DB, settings: Annotated[Settings, Depends(get_settings_dep)],
    service: Annotated[ModelService, Depends(get_model_service)],
    heart: Annotated[HeartService, Depends(get_heart_service)],
    file: Annotated[UploadFile, File(description="Fetal ultrasound image (PNG or JPEG)")],
    analysis: Annotated[Literal["auto", "heart", "head"], Form(description="As /analyze")] = "auto",
    pixel_size_mm: Annotated[float | None, Form(gt=0, le=1.0, description="Head images: mm per pixel")] = None,
    uncertainty: Annotated[bool, UNCERTAINTY_FORM] = True,
) -> UploadResponse:
    """Ultrasound → the existing ``/analyze`` pipeline (heart first, head as one part). The visit's GA is used for the
    head centile (INTERGROWTH-21st, 14-40 weeks). An image that is neither view returns 422 and is not stored."""
    v = _visit(db, visit_id)
    image_service.check_declared_type(file, settings)
    data = await image_service.read_limited(file, settings.max_upload_bytes)
    gray = image_service.decode_grayscale(data, settings)
    ga_w = v.ga_days / 7
    ga_w = ga_w if GA_MIN_WEEKS <= ga_w <= GA_MAX_WEEKS else None
    res = await run_in_threadpool(_analyze, service, heart, gray, analysis, pixel_size_mm, ga_w, uncertainty)
    payload = recordings.strip_images(res.model_dump(mode="json"))
    src = f"upload: {file.filename}"
    if res.heart is not None:
        h = res.heart
        cols = {"ctr": h.ctr, "ctar": h.ctar,
                "low_reliability": h.uncertainty.low_reliability if h.uncertainty else None}
        return _store(db, v, "heart_us", cols, payload, src)
    if res.head is not None:
        hd = res.head
        plane = {"pass": True, "warn": False}.get(hd.plane_check.status)
        if hd.measurement_withheld:
            plane = False
        cols = {"hc_mm": hd.head_circumference_mm, "plane_ok": plane,
                "hc_z": hd.growth.z_score if hd.growth else None,
                "hc_centile": hd.growth.centile if hd.growth else None,
                "low_reliability": hd.uncertainty.low_reliability if hd.uncertainty else None}
        return _store(db, v, "head_us", cols, payload, src)
    raise UnprocessableError(f"Image not recognised as a heart or head view; nothing stored. {res.routing.message}")


@router.post("/visits/{visit_id}/maternal", response_model=UploadResponse, tags=["pregnancy"],
             responses={**AUTH, **_err(404, 422, 503)})
def upload_maternal(visit_id: int, vitals: MaternalVitals, _: Doctor, db: DB,
                    service: Annotated[MaternalService, Depends(require_maternal)]) -> UploadResponse:
    """Maternal vitals → M4 (temperature-scaled XGBoost, UCI Maternal Health Risk): low / mid / high risk with the
    three features that pushed the prediction most. Context for the baby's risk, not a diagnosis."""
    v = _visit(db, visit_id)
    pred = service.predict(vitals.model_dump())
    cols = {"maternal_risk": pred["risk"], "maternal_p_high": pred["p_high"]}
    return _store(db, v, "maternal", cols, {"vitals": vitals.model_dump(), **pred}, "entered vitals")


# ---------------------------------------------------------------- alerts
@router.get("/alerts", response_model=list[AlertOut], tags=["pregnancy"], responses=AUTH)
def list_alerts(_: Doctor, db: DB,
                status_: Annotated[Literal["open", "acknowledged", "resolved", "active", "all"] | None,
                                   Query(alias="status", description="active = open + acknowledged")] = "active",
                patient_id: int | None = None) -> list[AlertOut]:
    """Alerts, most severe first (level, then heart-first module order, then rule)."""
    q = select(Alert)
    if patient_id is not None:
        q = q.where(Alert.patient_id == patient_id)
    if status_ == "active":
        q = q.where(Alert.status != "resolved")
    elif status_ != "all":
        q = q.where(Alert.status == status_)
    return [AlertOut.model_validate(a) for a in sorted(db.scalars(q), key=_alert_key)]


def _alert(db: Session, alert_id: int) -> Alert:
    a = db.get(Alert, alert_id)
    if a is None:
        raise NotFoundError(f"Alert {alert_id} not found")
    return a


@router.post("/alerts/{alert_id}/acknowledge", response_model=AlertOut, tags=["pregnancy"],
             responses={**AUTH, **_err(404, 409)})
def acknowledge_alert(alert_id: int, _: Doctor, db: DB) -> AlertOut:
    """The doctor has seen the alert (it stays active until resolved). Acknowledging twice is a no-op."""
    a = _alert(db, alert_id)
    if a.status == "resolved":
        raise ConflictError("Alert is already resolved")
    if a.status == "open":
        a.status, a.acknowledged_at = "acknowledged", utcnow()
        db.commit()
    return AlertOut.model_validate(a)


@router.post("/alerts/{alert_id}/resolve", response_model=AlertOut, tags=["pregnancy"],
             responses={**AUTH, **_err(404, 409)})
def resolve_alert(alert_id: int, _: Doctor, db: DB) -> AlertOut:
    a = _alert(db, alert_id)
    if a.status == "resolved":
        raise ConflictError("Alert is already resolved")
    a.status, a.resolved_at = "resolved", utcnow()
    db.commit()
    return AlertOut.model_validate(a)


# ---------------------------------------------------------------- timeline and parent view
def _point(v: Visit, value, module: str, flagged: bool) -> SeriesPoint:
    return SeriesPoint(visit_id=v.id, visit_date=v.visit_date, ga_days=v.ga_days, ga_weeks=round(v.ga_days / 7, 2),
                       value=value, module=module, flagged=flagged)


@router.get("/patients/{patient_id}/timeline", response_model=TimelineResponse, tags=["pregnancy"],
            responses={**AUTH, **_err(404)})
def timeline(patient_id: int, _: Doctor, db: DB) -> TimelineResponse:
    """Per-patient series against gestational age, heart first, with each series' reference band. Measurements the
    alert rules treat as re-scans (low coverage, unreliable, plane not confirmed) are left out of the series."""
    p = _patient(db, patient_id)
    lo, hi = FHR_NORMAL_BPM
    fhr, ctar, ctr, hc, mat = [], [], [], [], []
    for v in sorted_visits(p):
        r = {x.module: x for x in v.results}
        if (c := r.get("ctg")) and c.fhr_baseline_bpm is not None:
            fhr.append(_point(v, round(c.fhr_baseline_bpm, 1), "ctg", not lo <= c.fhr_baseline_bpm <= hi))
        if ((b := r.get("heartbeat")) and b.fhr_bpm is not None
                and (b.fhr_coverage is None or b.fhr_coverage >= MIN_RECORDING_COVERAGE)):
            fhr.append(_point(v, round(b.fhr_bpm, 1), "heartbeat", not lo <= b.fhr_bpm <= hi))
        if (h := r.get("heart_us")) and not h.low_reliability:
            if h.ctar is not None:
                ctar.append(_point(v, round(h.ctar, 3), "heart_us", h.ctar >= CTAR_NORMAL_BELOW))
            if h.ctr is not None:
                ctr.append(_point(v, round(h.ctr, 3), "heart_us", False))
        if (d := r.get("head_us")) and d.hc_centile is not None and d.plane_ok is not False and not d.low_reliability:
            hc.append(_point(v, round(d.hc_centile, 1), "head_us", not 3 <= d.hc_centile <= 97))
        if (m := r.get("maternal")) and m.maternal_p_high is not None:
            mat.append(_point(v, round(m.maternal_p_high, 3), "maternal", m.maternal_risk == "high risk"))
    series = [
        Series(key="fhr", label="Fetal heart rate", unit="bpm", band=(lo, hi), points=fhr,
               reference="FIGO 2015 4.1.1: normal baseline 110-160 bpm (CTG baseline; recording median is a "
                         "short-recording estimate)"),
        Series(key="ctar", label="Heart-to-chest area ratio", unit="ratio", band=(0.0, CTAR_NORMAL_BELOW),
               points=ctar, reference="ASE 2023 fetal echocardiography guideline, Table 3: normal < 0.34"),
        Series(key="ctr", label="Cardiothoracic diameter ratio", unit="ratio", band=None, points=ctr,
               reference="Information only: no diameter cut-off is applied"),
        Series(key="hc_centile", label="Head circumference centile", unit="centile", band=(3.0, 97.0), points=hc,
               reference="INTERGROWTH-21st fetal growth standard (Papageorghiou et al. 2014): 3rd-97th centile"),
        Series(key="maternal_p_high", label="Maternal high-risk probability (M4)", unit="probability", band=None,
               points=mat, reference="M4 model on UCI Maternal Health Risk; context, not a diagnosis"),
    ]
    return TimelineResponse(patient_id=p.id, ga_days_today=_ga_today(p), edd=p.edd, series=series)


PARENT_NOTE = ("These are follow-ups your care team has planned. They are not a diagnosis. Please ask your doctor or "
               "midwife about any result.")


@router.get("/patients/{patient_id}/parent", response_model=ParentView, tags=["pregnancy"],
            responses={**AUTH, **_err(404)})
def parent_view(patient_id: int, user: Annotated[DemoUser, Depends(current_user)], db: DB) -> ParentView:
    """The parent's view: dates, checks done and plain-language follow-ups. No numbers, no findings, no diagnoses.
    A parent token opens only its own patient; a doctor may preview any."""
    if user.role == "parent" and user.patient_id != patient_id:
        raise ForbiddenError("A parent can only see their own pregnancy")
    p = _patient(db, patient_id)
    g = _ga_today(p)
    msgs = []
    for a in sorted((a for a in p.alerts if a.status != "resolved"), key=_alert_key):
        if a.parent_text not in msgs:
            msgs.append(a.parent_text)
    visits = [ParentVisit(visit_date=v.visit_date, ga_label=ga_label(v.ga_days),
                          checks=[PARENT_WHAT[r.module] for r in sorted(v.results,
                                                                       key=lambda r: MODULE_ORDER.index(r.module))])
              for v in sorted_visits(p)]
    # Demo names carry the doctor's scenario after ":" (e.g. "Demo D: falling heart rate ..."): a finding, so the
    # parent sees only the part before it.
    name = p.display_name.split(":")[0].strip() if p.is_demo else p.display_name
    return ParentView(display_name=name, ga_label_today=None if g is None else ga_label(g), edd=p.edd,
                      trimester=None if g is None else trimester(g), messages=msgs, visits=visits, note=PARENT_NOTE)
