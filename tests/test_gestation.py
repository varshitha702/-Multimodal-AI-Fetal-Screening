"""Gestational-age arithmetic (V01-V06): EDD = LMP + 280 days (ACOG CO 700 / Naegele), GA labels, date checks."""
from datetime import date

import pytest

from ml.gestation import edd_from_lmp, ga_days, ga_label, ga_weeks, lmp_from_edd, resolve_dates, trimester


def test_v01_edd_is_lmp_plus_280_days():
    assert edd_from_lmp(date(2026, 1, 1)) == date(2026, 10, 8)
    assert lmp_from_edd(date(2026, 10, 8)) == date(2026, 1, 1)
    assert edd_from_lmp(date(2024, 2, 29)) == date(2024, 12, 5)      # leap day


def test_v02_ga_days_weeks_and_label():
    lmp = date(2026, 1, 1)
    assert ga_days(lmp, date(2026, 6, 22)) == 172 and ga_label(172) == "24+4"
    assert ga_weeks(lmp, date(2026, 1, 15)) == pytest.approx(2.0)
    assert ga_label(280) == "40+0" and ga_label(0) == "0+0"


def test_v03_dates_outside_pregnancy_rejected():
    lmp = date(2026, 1, 1)
    with pytest.raises(ValueError):
        ga_days(lmp, date(2025, 12, 31))
    with pytest.raises(ValueError):
        ga_days(lmp, date(2026, 12, 1))                               # > 45 weeks
    assert ga_days(lmp, date(2026, 11, 11)) == 314                    # 44+6 still accepted
    with pytest.raises(ValueError):
        ga_label(-1)


def test_v04_resolve_dates():
    lmp, edd = date(2026, 1, 1), date(2026, 10, 8)
    assert resolve_dates(lmp, None) == (lmp, edd)
    assert resolve_dates(None, edd) == (lmp, edd)
    assert resolve_dates(lmp, date(2026, 10, 9)) == (lmp, date(2026, 10, 9))   # one day tolerance
    with pytest.raises(ValueError):
        resolve_dates(lmp, date(2026, 10, 20))
    with pytest.raises(ValueError):
        resolve_dates(None, None)


@pytest.mark.parametrize(("days", "t"), [(97, 1), (98, 2), (195, 2), (196, 3)])
def test_v05_trimester_boundaries(days, t):
    assert trimester(days) == t


def test_v06_ga_label_rounds_down_to_completed_days():
    assert ga_label(6) == "0+6" and ga_label(7) == "1+0"
