"""Keep the stored alerts in step with the module results (Brief 4, M6c; ADR-0012).

The rules live in `ml/alerts.py` (pure functions). After a result is stored at visit V, `sync_alerts` re-evaluates
V (with the visits up to V, for the trend rule) and the patient's latest visit, and for each of them:

* an alert that now fires and is not stored yet is added as **open**;
* an alert that is already stored (same visit, rule and module) keeps its status (a doctor's acknowledge or resolve
  is never undone) and gets the new reason text;
* an open or acknowledged alert of that visit that no longer fires (the result was replaced) is **resolved**
  automatically, with the time.

Alerts of other visits are never touched: an alert is only closed by a doctor or by new data at its own visit.
Academic research prototype, not a medical device.
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from backend.app.db.models import Alert, Patient, Visit, utcnow
from ml.alerts import AlertOut, ModuleData, VisitData, evaluate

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


def sorted_visits(patient: Patient) -> list[Visit]:
    return sorted(patient.visits, key=lambda v: (v.visit_date, v.id))


def alerts_at(visits: list[Visit], visit: Visit) -> list[AlertOut]:
    """Alerts that fire at `visit`, evaluated on the visits up to and including it."""
    upto = visits[: visits.index(visit) + 1]
    return evaluate(to_alert_input(upto)).alerts


def _sync_visit(s: Session, patient: Patient, visits: list[Visit], visit: Visit) -> None:
    now_firing = {(a.rule, a.module): a for a in alerts_at(visits, visit)}
    stored = [a for a in patient.alerts if a.visit_id == visit.id]
    keys = set()
    for a in stored:
        key = (a.rule, a.module)
        keys.add(key)
        if key in now_firing:
            new = now_firing[key]
            a.level, a.reason, a.next_step, a.parent_text = new.level, new.reason, new.next_step, new.parent_text
        elif a.status != "resolved":
            a.status, a.resolved_at = "resolved", utcnow()
    for key, a in now_firing.items():
        if key not in keys:
            patient.alerts.append(Alert(visit_id=visit.id, level=a.level, rule=a.rule, module=a.module,
                                        reason=a.reason, next_step=a.next_step, parent_text=a.parent_text,
                                        status="open"))
    s.flush()


def sync_alerts(s: Session, patient: Patient, visit: Visit) -> None:
    visits = sorted_visits(patient)
    _sync_visit(s, patient, visits, visit)
    if visits and visits[-1] is not visit:
        _sync_visit(s, patient, visits, visits[-1])
