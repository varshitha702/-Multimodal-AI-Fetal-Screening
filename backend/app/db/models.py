"""SQLAlchemy 2.0 models for the pregnancy timeline (ADR-0012).

* Patient = one pregnancy (LMP and EDD, EDD = LMP + 280 days; `ml/gestation.py`).
* Visit = one encounter on a date; its gestational age is derived from the LMP.
* ModuleResult = the output of one module within a visit (CTG trace -> M1, heartbeat recording -> M2, heart
  ultrasound -> CTR, head ultrasound -> HC, maternal vitals -> M4). The headline numbers used by the timeline and
  the alert engine are columns; the full module response is kept as JSON.
* Alert = one fired rule (level, rule id, module, reason, next step, parent text) with acknowledge / resolve state.

`is_demo` marks records built from public dataset samples; the UI labels them "demo data". No real patient data.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

from sqlalchemy import JSON, Boolean, Date, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

MODULES = ("ctg", "heartbeat", "heart_us", "head_us", "maternal")
ALERT_LEVELS = ("Re-scan", "Review", "Urgent")          # severity order, low -> high
ALERT_STATUS = ("open", "acknowledged", "resolved")


def utcnow() -> datetime:
    return datetime.now(UTC)


class Base(DeclarativeBase):
    pass


class Patient(Base):
    __tablename__ = "patients"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    display_name: Mapped[str] = mapped_column(String(120))
    lmp: Mapped[date] = mapped_column(Date)
    edd: Mapped[date] = mapped_column(Date)
    is_demo: Mapped[bool] = mapped_column(Boolean, default=False)
    demo_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    visits: Mapped[list[Visit]] = relationship(back_populates="patient", cascade="all, delete-orphan",
                                               order_by="Visit.visit_date")
    alerts: Mapped[list[Alert]] = relationship(back_populates="patient", cascade="all, delete-orphan")


class Visit(Base):
    __tablename__ = "visits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"), index=True)
    visit_date: Mapped[date] = mapped_column(Date)
    ga_days: Mapped[int] = mapped_column(Integer)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    patient: Mapped[Patient] = relationship(back_populates="visits")
    results: Mapped[list[ModuleResult]] = relationship(back_populates="visit", cascade="all, delete-orphan")


class ModuleResult(Base):
    __tablename__ = "module_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    visit_id: Mapped[int] = mapped_column(ForeignKey("visits.id", ondelete="CASCADE"), index=True)
    module: Mapped[str] = mapped_column(String(20))
    source: Mapped[str | None] = mapped_column(String(200), nullable=True)   # e.g. "CTU-UHB record 1022 (demo)"
    # headline numbers (None = not measured by this module)
    figo_category: Mapped[str | None] = mapped_column(String(20), nullable=True)
    fhr_baseline_bpm: Mapped[float | None] = mapped_column(Float, nullable=True)
    signal_loss_pct: Mapped[float | None] = mapped_column(Float, nullable=True)
    fhr_bpm: Mapped[float | None] = mapped_column(Float, nullable=True)          # M2 median estimate
    fhr_coverage: Mapped[float | None] = mapped_column(Float, nullable=True)
    ctr: Mapped[float | None] = mapped_column(Float, nullable=True)
    ctar: Mapped[float | None] = mapped_column(Float, nullable=True)
    low_reliability: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    hc_mm: Mapped[float | None] = mapped_column(Float, nullable=True)
    hc_z: Mapped[float | None] = mapped_column(Float, nullable=True)
    hc_centile: Mapped[float | None] = mapped_column(Float, nullable=True)
    plane_ok: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    maternal_risk: Mapped[str | None] = mapped_column(String(20), nullable=True)
    maternal_p_high: Mapped[float | None] = mapped_column(Float, nullable=True)
    payload: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    visit: Mapped[Visit] = relationship(back_populates="results")


class Alert(Base):
    __tablename__ = "alerts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    patient_id: Mapped[int] = mapped_column(ForeignKey("patients.id", ondelete="CASCADE"), index=True)
    visit_id: Mapped[int | None] = mapped_column(ForeignKey("visits.id", ondelete="CASCADE"), nullable=True)
    level: Mapped[str] = mapped_column(String(10))
    rule: Mapped[str] = mapped_column(String(10))
    module: Mapped[str] = mapped_column(String(20))
    reason: Mapped[str] = mapped_column(Text)
    next_step: Mapped[str] = mapped_column(Text)
    parent_text: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(15), default="open")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    patient: Mapped[Patient] = relationship(back_populates="alerts")
