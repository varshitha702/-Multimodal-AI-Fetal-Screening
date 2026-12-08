"""Explainable alert rules across a pregnancy (Brief 4, M6b; ADR-0012).

Input: a patient's visits in date order, each with the results of the modules that were run. Output: alerts, each
with level, rule id, module, reason (for the doctor), next step and a plain-language parent text, plus the list of
what was **not assessed** at the latest visit (never assumed normal). Pure functions, no database.

Levels (most severe first): Urgent > Review > Re-scan. Order of alerts: level, then module heart first (CTG, heartbeat
recording, heart ultrasound, head ultrasound, maternal), then rule id.

| Rule | Module | Condition | Level | Source |
|---|---|---|---|---|
| A1 | CTG | FIGO 2015 category pathological | Urgent | FIGO 2015 Table 1 (ml/figo.py) |
| A2 | CTG | FIGO 2015 category suspicious | Review | FIGO 2015 Table 1 |
| A3 | CTG | trace not assessable (too much signal loss / no UC with decelerations) | Re-scan | ml/figo.py |
| A4 | Heartbeat | recording FHR (median, 10-s windows) < 110 or > 160 bpm | Review | FIGO 2015 4.1.1 (110-160) |
| A5 | Heartbeat | estimate in < 50 % of windows | Re-scan | design choice (MODEL_CARD M2) |
| A6 | CTG / heartbeat | FHR fell >= 20 bpm, measurements <= 14 days apart | Review | **design choice** |
| A7 | Heart US | area ratio >= 0.34 on a reliable measurement | Review | ASE 2023 Table 3 (ml/fusion.py) |
| A8 | Heart / head US | TTA low reliability, heart not found, plane not confirmed | Re-scan | TTA, plane gate |
| A9 | Head US | HC < 3rd or > 97th INTERGROWTH-21st centile | Review | Papageorghiou et al. 2014 (|z| > 1.88) |
| A10 | Maternal | model predicts high risk | Review | M4 model (context, not a diagnosis) |

A4 uses FIGO's intrapartum baseline range as the reference for a short recording; it is not a FIGO baseline (that
needs 10 minutes), so the reason says "confirm with a CTG". A6 is ours: the threshold and the 14-day window are
chosen so the slow, expected fall of FHR over months does not fire; it is documented as a design choice.
Academic research prototype, not a medical device.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from ml.fusion import CTAR_NORMAL_BELOW, Z_P3_P97
from ml.gestation import ga_label

LEVELS = ("Re-scan", "Review", "Urgent")            # low -> high
MODULE_ORDER = ("ctg", "heartbeat", "heart_us", "head_us", "maternal")
MODULE_NAMES = {"ctg": "CTG trace", "heartbeat": "Heartbeat recording", "heart_us": "Heart ultrasound",
                "head_us": "Head ultrasound", "maternal": "Maternal vitals"}
# FIGO 2015 4.1.1, p.16: "Normal baseline: a value between 110 and 160 bpm." (same constant as ml/figo.py)
FHR_NORMAL_BPM = (110.0, 160.0)
MIN_RECORDING_COVERAGE = 0.5                       # design choice (A5)
TREND_DROP_BPM = 20.0                              # design choice (A6)
TREND_MAX_DAYS = 14                                # design choice (A6)

NEXT_STEP = {"Urgent": "Inform the doctor now; assess the mother and baby today.",
             "Review": "Doctor to review the result at the next opportunity (within days).",
             "Re-scan": "Repeat the measurement; no conclusion can be drawn from this one."}
PARENT_TEXT = {"Urgent": "Your baby's {what} needs to be checked by your doctor today. Please contact the clinic now.",
               "Review": "Your doctor would like to look at your {what} more closely. "
                         "This is a routine follow-up, not a diagnosis.",
               "Re-scan": "The {what} did not record clearly, so it will be repeated. "
                          "This happens often and is not a sign of a problem."}
PARENT_WHAT = {"ctg": "heart-rate tracing", "heartbeat": "heartbeat recording", "heart_us": "heart scan",
               "head_us": "head-size scan", "maternal": "check-up results"}


@dataclass
class ModuleData:
    """Headline numbers of one module result (None = not measured)."""

    figo_category: str | None = None           # normal / suspicious / pathological / not_assessable
    fhr_baseline_bpm: float | None = None
    fhr_bpm: float | None = None               # M2 median of 10-s windows
    fhr_coverage: float | None = None
    ctar: float | None = None
    heart_found: bool | None = None
    low_reliability: bool | None = None
    plane_ok: bool | None = None
    hc_z: float | None = None
    hc_centile: float | None = None
    maternal_risk: str | None = None           # low risk / mid risk / high risk


@dataclass
class VisitData:
    visit_date: date
    ga_days: int
    results: dict[str, ModuleData] = field(default_factory=dict)
    visit_id: int | None = None


@dataclass
class AlertOut:
    level: str
    rule: str
    module: str
    reason: str
    next_step: str
    parent_text: str
    visit_id: int | None = None
    visit_date: date | None = None


@dataclass
class Evaluation:
    alerts: list[AlertOut]
    not_assessed: list[str]
    level: str | None                           # highest alert level, None = no alert


def _alert(level: str, rule: str, module: str, reason: str, v: VisitData) -> AlertOut:
    return AlertOut(level, rule, module, f"{reason} (GA {ga_label(v.ga_days)})", NEXT_STEP[level],
                    PARENT_TEXT[level].format(what=PARENT_WHAT[module]), v.visit_id, v.visit_date)


def _visit_alerts(v: VisitData) -> list[AlertOut]:
    out: list[AlertOut] = []
    ctg = v.results.get("ctg")
    if ctg and ctg.figo_category:
        cat = ctg.figo_category
        if cat == "pathological":
            out.append(_alert("Urgent", "A1", "ctg", "CTG classified pathological (FIGO 2015)", v))
        elif cat == "suspicious":
            out.append(_alert("Review", "A2", "ctg", "CTG classified suspicious (FIGO 2015)", v))
        elif cat == "not_assessable":
            out.append(_alert("Re-scan", "A3", "ctg", "CTG could not be classified (signal loss or missing "
                              "contractions channel)", v))
    hb = v.results.get("heartbeat")
    if hb:
        if hb.fhr_coverage is not None and hb.fhr_coverage < MIN_RECORDING_COVERAGE:
            out.append(_alert("Re-scan", "A5", "heartbeat", f"heart rate found in only {hb.fhr_coverage:.0%} of "
                              "the recording", v))
        elif hb.fhr_bpm is not None and not FHR_NORMAL_BPM[0] <= hb.fhr_bpm <= FHR_NORMAL_BPM[1]:
            side = "below" if hb.fhr_bpm < FHR_NORMAL_BPM[0] else "above"
            out.append(_alert("Review", "A4", "heartbeat", f"recorded fetal heart rate {hb.fhr_bpm:.0f} bpm is "
                              f"{side} 110-160 bpm (FIGO 2015 normal baseline); confirm with a CTG", v))
    us = v.results.get("heart_us")
    if us:
        if us.heart_found is False or us.low_reliability:
            why = "heart or thorax not found" if us.heart_found is False else "measurement unreliable (TTA)"
            out.append(_alert("Re-scan", "A8", "heart_us", f"heart ultrasound: {why}", v))
        elif us.ctar is not None and us.ctar >= CTAR_NORMAL_BELOW:
            out.append(_alert("Review", "A7", "heart_us", f"heart-to-chest area ratio {us.ctar:.2f} at or above "
                              "0.34 (ASE 2023: normal < 0.34); heart may be enlarged", v))
    head = v.results.get("head_us")
    if head:
        if head.plane_ok is False or head.low_reliability:
            why = "standard plane not confirmed" if head.plane_ok is False else "measurement unreliable (TTA)"
            out.append(_alert("Re-scan", "A8", "head_us", f"head ultrasound: {why}", v))
        elif head.hc_z is not None and abs(head.hc_z) > Z_P3_P97:
            side = "below the 3rd" if head.hc_z < 0 else "above the 97th"
            c = f", centile {head.hc_centile:.1f}" if head.hc_centile is not None else ""
            out.append(_alert("Review", "A9", "head_us", f"head circumference {side} INTERGROWTH-21st centile "
                              f"(z = {head.hc_z:+.2f}{c})", v))
    mat = v.results.get("maternal")
    if mat and mat.maternal_risk == "high risk":
        out.append(_alert("Review", "A10", "maternal", "maternal vitals classified high risk by the M4 model "
                          "(context for the baby's risk, not a diagnosis)", v))
    return out


def _fhr_points(visits: list[VisitData]) -> list[tuple[VisitData, float, str]]:
    pts = []
    for v in visits:
        ctg, hb = v.results.get("ctg"), v.results.get("heartbeat")
        if ctg and ctg.fhr_baseline_bpm is not None:
            pts.append((v, ctg.fhr_baseline_bpm, "ctg"))
        elif hb and hb.fhr_bpm is not None and (hb.fhr_coverage is None or hb.fhr_coverage >= MIN_RECORDING_COVERAGE):
            pts.append((v, hb.fhr_bpm, "heartbeat"))
    return pts


def _trend_alert(visits: list[VisitData]) -> AlertOut | None:
    """A6: latest FHR at least 20 bpm below an FHR measured within the previous 14 days (design choice)."""
    pts = _fhr_points(visits)
    if len(pts) < 2:
        return None
    last_v, last_bpm, module = pts[-1]
    for v, bpm, _ in pts[:-1]:
        days = (last_v.visit_date - v.visit_date).days
        if 0 < days <= TREND_MAX_DAYS and bpm - last_bpm >= TREND_DROP_BPM:
            return _alert("Review", "A6", module, f"fetal heart rate fell from {bpm:.0f} to {last_bpm:.0f} bpm in "
                          f"{days} days (rule: fall >= 20 bpm within 14 days, a design choice)", last_v)
    return None


def evaluate(visits: list[VisitData]) -> Evaluation:
    """Alerts for the latest visit (plus the trend rule over all visits) and what that visit did not assess."""
    if not visits:
        return Evaluation([], ["No visit recorded"], None)
    visits = sorted(visits, key=lambda v: v.visit_date)
    latest = visits[-1]
    alerts = _visit_alerts(latest)
    trend = _trend_alert(visits)
    if trend:
        alerts.append(trend)
    alerts.sort(key=lambda a: (-LEVELS.index(a.level), MODULE_ORDER.index(a.module), int(a.rule[1:])))
    missing = [f"{MODULE_NAMES[m]} (not done at this visit)" for m in MODULE_ORDER if m not in latest.results]
    level = alerts[0].level if alerts else None
    return Evaluation(alerts, missing, level)


def evaluate_each_visit(visits: list[VisitData]) -> list[AlertOut]:
    """Alerts as they would have fired at every visit, in date order (for seeding the history)."""
    visits = sorted(visits, key=lambda v: v.visit_date)
    out: list[AlertOut] = []
    for i in range(len(visits)):
        out += evaluate(visits[: i + 1]).alerts
    return out
