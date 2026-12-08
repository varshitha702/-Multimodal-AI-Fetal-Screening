"""Demo patients for the pregnancy timeline, built only from public-dataset results (Brief 4, M6a).

    python -m backend.app.db.seed [--reset]

Every patient is fictional and marked `is_demo`; every module result names its source (e.g. "CTU-UHB record 1007").
Visits of one demo patient combine recordings and images from **different** public subjects (no public dataset
follows one pregnancy across modules), which the demo note says. Numbers come from the committed model outputs:
`outputs/ctu_features.csv` (M1), `outputs/heartbeat_windows.csv` (M2), `outputs/heart_test_predictions.csv` and
`outputs/heart_uncertainty_predictions.csv` (heart), `outputs/test_predictions.csv` + `outputs/hc18_plane_check.csv` +
`outputs/uncertainty_predictions.csv` (head), `data/splits/maternal_split.csv` + `outputs/maternal_xgb.json` (M4).
Alerts are produced by `ml/alerts.py`; alerts of earlier visits are stored as resolved, those of the latest visit as
open. Academic research prototype, not a medical device.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import delete, select
from sqlalchemy.orm import Session, sessionmaker

from backend.app.db.models import Alert, ModuleResult, Patient, Visit, utcnow
from backend.app.db.session import get_engine
from ml.alerts import ModuleData, VisitData, evaluate_each_visit
from ml.gestation import edd_from_lmp, ga_days
from ml.intergrowth import assess_hc

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs"
# TTA thresholds chosen on validation (outputs/heart_uncertainty_calibration.json, outputs/uncertainty calibration)
HEART_TTA = json.loads((OUT / "heart_uncertainty_calibration.json").read_text())["thresholds"]
DEMO_NOTE = ("Demo data: a fictional pregnancy assembled from public research datasets (CTU-UHB, Matonia et al. 2020, "
             "FOCUS, HC18, UCI Maternal Health Risk). Each visit uses a different public subject.")


# ---------------------------------------------------------------- sample lookups (public data only)
def ctg(record: int) -> tuple[dict, str]:
    f = pd.read_csv(OUT / "ctu_features.csv")
    r = f[(f.record == record) & (f.segment == "stage1")].iloc[0]
    return ({"figo_category": r.figo_category, "fhr_baseline_bpm": float(r.baseline_bpm),
             "signal_loss_pct": float(r.signal_loss_pct)}, f"CTU-UHB record {record} (first stage)")


def heartbeat(rec: str) -> tuple[dict, str]:
    w = pd.read_csv(OUT / "heartbeat_windows.csv", dtype={"record": str})
    g = w[(w.dataset == "ECG-test pregnancy (B1)") & (w.record == rec)]
    return ({"fhr_bpm": float(g.est_bpm.median()), "fhr_coverage": float(g.est_bpm.notna().mean())},
            f"Matonia 2020 B1_Pregnancy_{rec} (abdominal ECG)")


def heart_us(image_no: int) -> tuple[dict, str]:
    img = f"testing/images/{image_no:03d}.png"
    p = pd.read_csv(OUT / "heart_test_predictions.csv").set_index("image").loc[img]
    u = pd.read_csv(OUT / "heart_uncertainty_predictions.csv").set_index("image").loc[img]
    low = bool(u.ctr_tta_sd > HEART_TTA["ctr_sd"] or u.disagreement_fraction > HEART_TTA["disagreement_fraction"])
    return ({"ctr": float(p.pred_ctr), "ctar": float(p.pred_ctar), "low_reliability": low},
            f"FOCUS test image {image_no:03d}")


def head_us(ga_w: float, target_z: float) -> tuple[dict, str]:
    """The HC18 test image whose predicted HC is closest to target_z at this gestational age (plane-checked)."""
    t = pd.read_csv(OUT / "test_predictions.csv")
    pc = pd.read_csv(OUT / "hc18_plane_check.csv")
    plane = pc[pc["set"] == "training_set"].drop_duplicates("image").set_index("image")["passed"]
    t = t[t.filename.map(plane).fillna(False).astype(bool)]
    z = t.hc_pred_mm.apply(lambda h: assess_hc(h, ga_w).z_score)
    r = t.loc[(z - target_z).abs().idxmin()]
    a = assess_hc(r.hc_pred_mm, ga_w)
    return ({"hc_mm": float(r.hc_pred_mm), "hc_z": float(a.z_score), "hc_centile": float(a.centile),
             "plane_ok": True, "low_reliability": False}, f"HC18 image {r.filename}")


def maternal(risk: str) -> tuple[dict, str]:
    """First test-split row whose model prediction is `risk` (temperature-scaled XGBoost, M4)."""
    import xgboost as xgb

    from ml.maternal_model import apply_temperature
    from ml.maternal_risk import CLASSES, FEATURES

    s = pd.read_csv(ROOT / "data" / "splits" / "maternal_split.csv")
    s = s[s.split == "test"].reset_index(drop=True)
    meta = json.loads((OUT / "maternal_model.json").read_text())
    m = xgb.XGBClassifier()
    m.load_model(OUT / "maternal_xgb.json")
    p = apply_temperature(m.predict_proba(s[FEATURES].to_numpy(float)), meta["temperature"])
    i = int(np.flatnonzero(p.argmax(1) == CLASSES.index(risk))[0])
    return ({"maternal_risk": risk, "maternal_p_high": float(p[i, CLASSES.index("high risk")]),
             "payload": {"vitals": {k: float(s.loc[i, k]) for k in FEATURES}}},
            f"UCI Maternal Health Risk test row {i}")


# ---------------------------------------------------------------- demo pregnancies
@dataclass
class DemoVisit:
    week: int
    day: int
    modules: dict      # module -> (fields, source)


def demo_patients() -> list[tuple[str, int, list[DemoVisit]]]:
    """(name, current GA in days, visits) for each demo pregnancy."""
    return [
        ("Demo A: routine pregnancy", 39 * 7 + 2, [
            DemoVisit(12, 3, {"maternal": maternal("low risk")}),
            DemoVisit(20, 4, {"heart_us": heart_us(1)}),
            DemoVisit(32, 1, {"heartbeat": heartbeat("05")}),
            DemoVisit(34, 2, {"head_us": head_us(34 + 2 / 7, 0.0), "heartbeat": heartbeat("04")}),
            DemoVisit(39, 2, {"ctg": ctg(1004)}),
        ]),
        ("Demo B: pathological labour trace", 40 * 7 + 1, [
            DemoVisit(20, 1, {"heart_us": heart_us(6), "maternal": maternal("low risk")}),
            DemoVisit(33, 0, {"heartbeat": heartbeat("02")}),
            DemoVisit(40, 1, {"ctg": ctg(1007)}),
        ]),
        ("Demo C: measurements to repeat", 24 * 7, [
            DemoVisit(14, 0, {"maternal": maternal("high risk")}),
            DemoVisit(22, 0, {"heart_us": heart_us(44)}),
            DemoVisit(24, 0, {"heartbeat": heartbeat("08"), "maternal": maternal("high risk")}),
        ]),
        ("Demo D: falling heart rate and small head", 35 * 7 + 3, [
            DemoVisit(20, 3, {"heart_us": heart_us(12)}),
            DemoVisit(34, 3, {"heartbeat": heartbeat("01")}),
            DemoVisit(35, 3, {"heartbeat": heartbeat("03"), "head_us": head_us(35 + 3 / 7, -2.3)}),
        ]),
    ]


AD_FIELDS = set(ModuleData.__dataclass_fields__)


def to_alert_input(visits: list[Visit]) -> list[VisitData]:
    out = []
    for v in visits:
        res = {}
        for r in v.results:
            d = {k: getattr(r, k) for k in AD_FIELDS if hasattr(r, k) and getattr(r, k) is not None}
            if r.module == "heart_us":
                d["heart_found"] = r.ctr is not None
            res[r.module] = ModuleData(**d)
        out.append(VisitData(v.visit_date, v.ga_days, res, v.id))
    return out


def store_alerts(s: Session, patient: Patient) -> None:
    s.execute(delete(Alert).where(Alert.patient_id == patient.id))
    visits = sorted(patient.visits, key=lambda v: v.visit_date)
    latest = visits[-1].id if visits else None
    for a in evaluate_each_visit(to_alert_input(visits)):
        resolved = a.visit_id != latest
        s.add(Alert(patient_id=patient.id, visit_id=a.visit_id, level=a.level, rule=a.rule, module=a.module,
                    reason=a.reason, next_step=a.next_step, parent_text=a.parent_text,
                    status="resolved" if resolved else "open", resolved_at=utcnow() if resolved else None))


def seed(session: Session, today: date | None = None, reset: bool = False) -> list[int]:
    today = today or date.today()
    if reset:
        for p in session.scalars(select(Patient).where(Patient.is_demo)):
            session.delete(p)
        session.flush()
    elif session.scalar(select(Patient.id).where(Patient.is_demo).limit(1)) is not None:
        return list(session.scalars(select(Patient.id).where(Patient.is_demo)))
    ids = []
    for name, ga_now, visits in demo_patients():
        lmp = today - timedelta(days=ga_now)
        p = Patient(display_name=name, lmp=lmp, edd=edd_from_lmp(lmp), is_demo=True, demo_note=DEMO_NOTE)
        session.add(p)
        for dv in visits:
            d = lmp + timedelta(days=dv.week * 7 + dv.day)
            v = Visit(visit_date=d, ga_days=ga_days(lmp, d), note="demo visit")
            p.visits.append(v)
            for module, (fields, source) in dv.modules.items():
                fields = dict(fields)
                payload = fields.pop("payload", None)
                v.results.append(ModuleResult(module=module, source=f"{source} (demo)", payload=payload, **fields))
        session.flush()
        store_alerts(session, p)
        ids.append(p.id)
    session.commit()
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description="Create the labelled demo patients")
    ap.add_argument("--reset", action="store_true", help="delete existing demo patients first")
    reset = ap.parse_args().reset
    with sessionmaker(get_engine())() as s:
        ids = seed(s, reset=reset)
        for p in s.scalars(select(Patient).where(Patient.id.in_(ids))):
            open_ = [f"{a.level} {a.rule}" for a in p.alerts if a.status == "open"]
            print(f"{p.id}: {p.display_name}: {len(p.visits)} visits, open alerts {open_}")


if __name__ == "__main__":
    main()
