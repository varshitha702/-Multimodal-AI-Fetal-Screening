"""Gestational age (GA) and estimated due date (EDD) arithmetic for the pregnancy timeline (Brief 4, M6a).

Convention: GA is counted in completed days from the first day of the last menstrual period (LMP), and the EDD is
LMP + 280 days (40 weeks; Naegele's rule). Source: ACOG Committee Opinion No. 700, "Methods for Estimating the Due
Date", Obstet Gynecol 129(5):e150-e154, 2017, doi:10.1097/AOG.0000000000002046. Its abstract (checked on PubMed,
PMID 28426621) says the GA and EDD "should be determined" from "the last menstrual period, the first accurate
ultrasound examination, or both"; the 280-day statement is in the paywalled full text and has **not** been checked
at source yet (docs/ADR-0012). Ultrasound re-dating is not implemented: the doctor enters the LMP or the EDD they
have settled on, and the other is derived.

GA is written "w+d" (e.g. 24+3 = 24 weeks 3 days). Academic research prototype, not a medical device.
"""

from __future__ import annotations

from datetime import date, timedelta

PREGNANCY_DAYS = 280           # LMP -> EDD (40 weeks)
MAX_GA_DAYS = 45 * 7           # refuse obviously wrong dates (beyond 45 weeks)


def edd_from_lmp(lmp: date) -> date:
    return lmp + timedelta(days=PREGNANCY_DAYS)


def lmp_from_edd(edd: date) -> date:
    return edd - timedelta(days=PREGNANCY_DAYS)


def ga_days(lmp: date, on: date) -> int:
    """Completed days of gestation on a date. Raises if the date is before the LMP or beyond 45 weeks."""
    d = (on - lmp).days
    if d < 0:
        raise ValueError(f"{on} is before the last menstrual period {lmp}")
    if d > MAX_GA_DAYS:
        raise ValueError(f"{on} is more than 45 weeks after the last menstrual period {lmp}")
    return d


def ga_weeks(lmp: date, on: date) -> float:
    return ga_days(lmp, on) / 7.0


def ga_label(days: int) -> str:
    """280 -> '40+0'; 171 -> '24+3'."""
    if days < 0:
        raise ValueError("negative gestational age")
    return f"{days // 7}+{days % 7}"


def trimester(days: int) -> int:
    """1: < 14+0 weeks, 2: 14+0 to 27+6, 3: from 28+0 (the common clinical split; used for display only)."""
    return 1 if days < 14 * 7 else 2 if days < 28 * 7 else 3


def resolve_dates(lmp: date | None, edd: date | None) -> tuple[date, date]:
    """Return (lmp, edd) from whichever was given; if both, they must agree to within a day."""
    if lmp is None and edd is None:
        raise ValueError("give the last menstrual period or the due date")
    if lmp is None:
        return lmp_from_edd(edd), edd
    if edd is None:
        return lmp, edd_from_lmp(lmp)
    if abs((edd - edd_from_lmp(lmp)).days) > 1:
        raise ValueError("last menstrual period and due date disagree (EDD should be LMP + 280 days)")
    return lmp, edd
