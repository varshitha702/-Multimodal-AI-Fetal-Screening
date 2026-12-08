"""Request / response models for the pregnancy tool (Brief 4, M6c)."""
from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.app.schemas.prediction import DISCLAIMER

Role = Literal["doctor", "parent"]
Level = Literal["Urgent", "Review", "Re-scan"]
Module = Literal["ctg", "heartbeat", "heart_us", "head_us", "maternal"]
AlertStatus = Literal["open", "acknowledged", "resolved"]


class LoginRequest(BaseModel):
    role: Role
    patient_id: int | None = Field(default=None, description="Required for a parent: the pregnancy they may see")

    @model_validator(mode="after")
    def _parent_needs_patient(self):
        if self.role == "parent" and self.patient_id is None:
            raise ValueError("a parent login needs patient_id")
        return self


class LoginResponse(BaseModel):
    token: str
    token_type: Literal["bearer"] = "bearer"
    role: Role
    patient_id: int | None
    expires_at: int = Field(description="Unix time")
    note: str = "Demo login only: no passwords, no accounts. Not real authentication."


class MeResponse(BaseModel):
    role: Role
    patient_id: int | None


class PatientCreate(BaseModel):
    display_name: str = Field(min_length=1, max_length=120)
    lmp: date | None = Field(default=None, description="First day of the last menstrual period")
    edd: date | None = Field(default=None, description="Estimated due date (LMP + 280 days)")

    @model_validator(mode="after")
    def _one_date(self):
        if self.lmp is None and self.edd is None:
            raise ValueError("give lmp or edd")
        return self


class AlertOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    patient_id: int
    visit_id: int | None
    level: Level
    rule: str
    module: Module
    reason: str
    next_step: str
    parent_text: str
    status: AlertStatus
    created_at: datetime
    acknowledged_at: datetime | None
    resolved_at: datetime | None


class PatientSummary(BaseModel):
    id: int
    display_name: str
    lmp: date
    edd: date
    is_demo: bool
    demo_note: str | None
    ga_days_today: int | None = Field(description="None if today is beyond 45 weeks (pregnancy over)")
    ga_label_today: str | None
    visits: int
    last_visit_date: date | None
    open_alerts: int
    highest_open_level: Level | None


class ModuleResultOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    visit_id: int
    module: Module
    source: str | None
    figo_category: str | None
    fhr_baseline_bpm: float | None
    signal_loss_pct: float | None
    fhr_bpm: float | None
    fhr_coverage: float | None
    ctr: float | None
    ctar: float | None
    low_reliability: bool | None
    hc_mm: float | None
    hc_z: float | None
    hc_centile: float | None
    plane_ok: bool | None
    maternal_risk: str | None
    maternal_p_high: float | None
    payload: dict | None
    created_at: datetime


class VisitCreate(BaseModel):
    visit_date: date | None = Field(default=None, description="Default today; not in the future")
    note: str | None = Field(default=None, max_length=2000)


class VisitOut(BaseModel):
    id: int
    patient_id: int
    visit_date: date
    ga_days: int
    ga_label: str
    trimester: int
    note: str | None
    results: list[ModuleResultOut]
    not_done: list[str] = Field(description="Modules not run at this visit (never assumed normal)")


class EvaluationOut(BaseModel):
    level: Level | None = Field(description="Highest level of the latest visit's alerts; None = no alert")
    alerts: list[AlertOut] = Field(description="Open and acknowledged alerts of the patient, most severe first")
    not_assessed: list[str] = Field(description="What the latest visit did not assess")


class PatientDetail(BaseModel):
    patient: PatientSummary
    visits: list[VisitOut]
    evaluation: EvaluationOut
    disclaimer: str = DISCLAIMER


class UploadResponse(BaseModel):
    result: ModuleResultOut
    evaluation: EvaluationOut
    disclaimer: str = DISCLAIMER


class MaternalVitals(BaseModel):
    """UCI Maternal Health Risk features. Plausibility limits only; values outside the training range are flagged."""

    Age: float = Field(ge=10, le=70, description="years")
    SystolicBP: float = Field(ge=60, le=250, description="mmHg")
    DiastolicBP: float = Field(ge=30, le=150, description="mmHg")
    BS: float = Field(ge=2, le=30, description="blood glucose, mmol/L")
    BodyTemp: float = Field(ge=93, le=108, description="degrees Fahrenheit (as in the dataset)")
    HeartRate: float = Field(ge=30, le=200, description="maternal heart rate, bpm")

    @model_validator(mode="after")
    def _bp_order(self):
        if self.DiastolicBP >= self.SystolicBP:
            raise ValueError("DiastolicBP must be below SystolicBP")
        return self


class SeriesPoint(BaseModel):
    visit_id: int
    visit_date: date
    ga_days: int
    ga_weeks: float
    value: float | str
    module: Module
    flagged: bool = Field(description="Outside the reference band (or high risk)")


class Series(BaseModel):
    key: str
    label: str
    unit: str
    reference: str
    band: tuple[float, float] | None = Field(description="Reference band (low, high); None = no band")
    points: list[SeriesPoint]


class TimelineResponse(BaseModel):
    patient_id: int
    ga_days_today: int | None
    edd: date
    series: list[Series]
    disclaimer: str = DISCLAIMER


class ParentVisit(BaseModel):
    visit_date: date
    ga_label: str
    checks: list[str]


class ParentView(BaseModel):
    display_name: str
    ga_label_today: str | None
    edd: date
    trimester: int | None
    messages: list[str] = Field(description="Plain-language follow-ups; never names a finding or diagnosis")
    visits: list[ParentVisit]
    note: str
    disclaimer: str = DISCLAIMER
