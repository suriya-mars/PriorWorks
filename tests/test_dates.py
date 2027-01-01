from __future__ import annotations

from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from team_memory.dates import bound, day_start, find_dates, in_zone

TODAY = date(2026, 12, 31)
IST = ZoneInfo("Asia/Kolkata")
D13 = date(2026, 12, 13)


@pytest.mark.parametrize("text", [
    "What did Rohit do on 13th December?", "what did rohit do on the 13th of december", "13 Dec, what did he do",
    "What did Rohit do on December 13th?", "on Dec. 13, 2026", "Rohit's work on 13 december 2026",
    "What did Rohit do on 2026-12-13?", "on 13/12/2026", "on 12/13/2026", "on 13.12.2026.",
    "What did he do on the 13th?", "on the 13th in PaymentAPI",
])
def test_one_day(text):
    found = find_dates(text, TODAY)
    assert (found.first, found.last) == (D13, D13)
    assert "13 December 2026 (2026-12-13)" in found.label and "13" not in found.rest


@pytest.mark.parametrize("text, first, last", [
    ("from 10 to 13 December", date(2026, 12, 10), D13),
    ("between 10th and 13th december", date(2026, 12, 10), D13),
    ("december 10-13", date(2026, 12, 10), D13),
    ("between Dec 10 and Dec 13", date(2026, 12, 10), D13),
    ("from 2026-12-10 to 2026-12-13", date(2026, 12, 10), D13),
    ("from 30 november to 2 december", date(2026, 11, 30), date(2026, 12, 2)),
    ("from 28 december 2025 to 2 january 2026", date(2025, 12, 28), date(2026, 1, 2)),
    ("from 28 december to 2 january 2026", date(2025, 12, 28), date(2026, 1, 2)),
    ("since 13 december", D13, None),
    ("from 13 december", D13, None),
    ("after 13 december", date(2026, 12, 14), None),
    ("before 13 december", None, date(2026, 12, 12)),
    ("until 13 december", None, D13),
])
def test_ranges_and_open_ends(text, first, last):
    found = find_dates(f"what did rohit do {text}?", TODAY)
    assert (found.first, found.last) == (first, last)


def test_missing_year_means_the_latest_past_day():
    assert find_dates("on 13 december", date(2027, 1, 5)).first == D13
    assert find_dates("on 5 january", date(2027, 1, 5)).first == date(2027, 1, 5)
    assert find_dates("on 6 january", date(2027, 1, 5)).first == date(2026, 1, 6)
    assert find_dates("on 29 february", TODAY).first == date(2024, 2, 29)
    assert find_dates("on the 31st", date(2027, 3, 5)).first == date(2027, 1, 31)


@pytest.mark.parametrize("text", [
    "how did rohit do it", "attempt 5 may fail", "it may 10 times out of 20", "march 3 steps back",
    "on the 3rd attempt", "on 31 november", "31 february 2026", "who edited migrations/2026-12-13_init.sql",
    "version 1.13 december", "error 500 on port 8080", "3/4 tests pass", "logs-2026-12-13.txt", "", "2026-13-45",
])
def test_not_a_date(text):
    assert find_dates(text, TODAY) is None


def test_may_and_march_with_a_clear_sign():
    for text in ("on 5 may", "5th may", "may 5th", "may 5 2026", "since may 5"):
        assert find_dates(text, TODAY).first == date(2026, 5, 5), text


def test_rest_keeps_the_original_words():
    assert find_dates("How did Rohit fix JWT on 13 December?", TODAY).rest.split() == ["How", "did", "Rohit", "fix",
                                                                                   "JWT", "?"]


def test_bound_uses_the_team_zone():
    utc = timezone.utc
    assert bound("2026-12-13", IST).astimezone(utc).isoformat() == "2026-12-12T18:30:00+00:00"
    assert bound("2026-12-13", IST, until=True).astimezone(utc).isoformat() == "2026-12-13T18:30:00+00:00"
    assert bound("2026-12-13T09:30:00", IST).astimezone(utc).isoformat() == "2026-12-13T04:00:00+00:00"
    assert bound("2026-12-13T09:30:00Z", IST) == datetime(2026, 12, 13, 9, 30, tzinfo=utc)
    assert bound(None, IST) is None
    assert bound(datetime(2026, 12, 13), IST) == day_start(D13, IST)
    with pytest.raises(ValueError, match="2026-12-13"):
        bound("13th December", IST)


def test_day_of_a_clock_change_is_not_24_hours():
    berlin = ZoneInfo("Europe/Berlin")
    start, end = bound("2026-03-29", berlin), bound("2026-03-29", berlin, until=True)
    assert (end.astimezone(timezone.utc) - start.astimezone(timezone.utc)).total_seconds() == 23 * 3600


def test_in_zone():
    assert in_zone("2026-12-12T20:00:00+00:00", IST).strftime("%Y-%m-%d %H:%M") == "2026-12-13 01:30"
    assert in_zone(None, IST) is None
