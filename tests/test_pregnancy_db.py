"""Pregnancy database and demo seed (W01-W07): schema, labelled demo data from public results, cascade, FK."""
from datetime import date

import pytest
from sqlalchemy import func, inspect, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from backend.app.db.models import Alert, ModuleResult, Patient, Visit
from backend.app.db.seed import seed
from backend.app.db.session import make_engine
from ml.gestation import edd_from_lmp

TODAY = date(2026, 12, 8)


@pytest.fixture
def session(tmp_path):
    eng = make_engine(f"sqlite:///{(tmp_path / 't.db').as_posix()}")
    with Session(eng) as s:
        yield s


def test_w01_tables_created(session):
    assert set(inspect(session.get_bind()).get_table_names()) == {"patients", "visits", "module_results", "alerts"}


def test_w02_demo_patients_labelled_and_sourced(session):
    ids = seed(session, today=TODAY)
    assert len(ids) == 4
    patients = session.scalars(select(Patient)).all()
    assert all(p.is_demo and "Demo data" in p.demo_note and p.edd == edd_from_lmp(p.lmp) for p in patients)
    results = session.scalars(select(ModuleResult)).all()
    assert results and all(r.source.endswith("(demo)") for r in results)
    for p in patients:
        for v in p.visits:
            assert v.ga_days == (v.visit_date - p.lmp).days and v.visit_date <= TODAY


def test_w03_demo_alert_scenarios(session):
    seed(session, today=TODAY)
    open_by = {p.display_name.split(":")[0]: sorted(f"{a.level} {a.rule}" for a in p.alerts if a.status == "open")
               for p in session.scalars(select(Patient))}
    assert open_by == {"Demo A": [], "Demo B": ["Urgent A1"], "Demo C": ["Re-scan A5", "Review A10"],
                       "Demo D": ["Review A6", "Review A9"]}
    resolved = session.scalars(select(Alert).where(Alert.status == "resolved")).all()
    assert all(a.resolved_at is not None for a in resolved)


def test_w04_seed_is_idempotent_and_reset_rebuilds(session):
    first = seed(session, today=TODAY)
    assert seed(session, today=TODAY) == first
    assert session.scalar(select(func.count(Patient.id))) == 4
    seed(session, today=TODAY, reset=True)
    assert session.scalar(select(func.count(Patient.id))) == 4


def test_w05_deleting_patient_cascades(session):
    seed(session, today=TODAY)
    p = session.scalars(select(Patient)).first()
    session.delete(p)
    session.commit()
    assert session.scalar(select(func.count(Visit.id)).where(Visit.patient_id == p.id)) == 0
    assert session.scalar(select(func.count(Alert.id)).where(Alert.patient_id == p.id)) == 0


def test_w06_foreign_keys_enforced(session):
    session.add(Visit(patient_id=999, visit_date=TODAY, ga_days=100))
    with pytest.raises(IntegrityError):
        session.commit()


def test_w07_demo_d_trend_uses_two_recordings_a_week_apart(session):
    seed(session, today=TODAY)
    d = session.scalars(select(Patient).where(Patient.display_name.like("Demo D%"))).one()
    a6 = next(a for a in d.alerts if a.rule == "A6")
    assert "in 7 days" in a6.reason and "design choice" in a6.reason
