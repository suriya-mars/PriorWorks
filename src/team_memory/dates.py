"""Dates in questions and tool arguments, in the team's time zone (PLAN §11.8). Pure functions, no store access.

`find_dates("what did rohit do on 13th december", today)` understands:
    2026-12-13    13 december [2026]    13th of dec    december 13[th][, 2026]    13/12/2026    on the 13th
    ranges: "10 to 13 december", "december 10-13", "from 10 december to 2 january"
    open ends: since / after / before / until <date>
Without a year the most recent such day that is not in the future is meant.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, tzinfo

_MONTHS = {name: i for i, name in enumerate(
    "january february march april may june july august september october november december".split(), start=1)}
_MONTHS |= {name[:3]: i for name, i in _MONTHS.items()} | {"sept": 9}
_MON = rf"(?P<mon>{'|'.join(sorted(_MONTHS, key=len, reverse=True))})\b\.?"
_DAY = r"(?P<day>\d{1,2})(?P<ord>st|nd|rd|th)?"
_FROM_DAY = r"(?:(?P<day0>\d{1,2})(?:st|nd|rd|th)?\s*(?:-|–|to|and|until|till|through)\s*)?"
_YEAR = r"(?:,?\s+(?P<year>20\d\d)\b)?"
_START = r"(?<![\w./:#-])"  # not inside a path, a version, a time or an id
_END = r"(?![\w/-]|[.:]\w)"
_PATTERNS = [re.compile(p) for p in (
    rf"{_START}(?P<year>20\d\d)[-/](?P<monum>\d{{1,2}})[-/](?P<day>\d{{1,2}}){_END}",
    rf"{_START}(?P<a>\d{{1,2}})[/.-](?P<b>\d{{1,2}})[/.-](?P<year>20\d\d){_END}",
    rf"{_START}{_FROM_DAY}{_DAY}\s*(?:of\s+)?{_MON}{_YEAR}{_END}",
    rf"{_START}{_MON}\s*(?:the\s+)?{_FROM_DAY}{_DAY}{_YEAR}{_END}",
    # "on the 13th", but not "on the 3rd attempt"
    r"(?<=\bon the )(?P<day>\d{1,2})(?:st|nd|rd|th)(?=\s*(?:$|[?.!,;])|\s+(?:in|for|at|with|and)\b)",
)]
_VERB_MONTHS = {"may", "mar", "march"}  # "attempt 5 may fail", "march 3 steps": these need a clearer sign
_BEFORE_DATE_RE = re.compile(r"\b(on|since|after|before|until|till|by|from|between|to|and)\s+(?:the\s+)?$")
_JOIN_RE = re.compile(r"\s*(?:-|–|to|and|until|till|through)\s*(?:the\s+)?")


@dataclass(frozen=True)
class DateRange:
    """Whole days, both ends included; None = open."""

    first: date | None
    last: date | None
    label: str
    rest: str  # the question without the date words


def _day(year: int | None, month: int, day: int, today: date) -> date | None:
    """The date, or None if it does not exist. Without a year: the latest one that is not after today."""
    for y in [year] if year else range(today.year, today.year - 9, -1):  # 9: 29 February
        try:
            found = date(y, month, day)
        except ValueError:
            continue
        if year or found <= today:
            return found
    return None


def _this_or_last_month(day: int, today: date) -> date | None:
    first = today.replace(day=1)
    for _ in range(3):  # the 31st may be two months back
        try:
            found = first.replace(day=day)
        except ValueError:
            found = None
        if found and found <= today:
            return found
        first = (first - timedelta(days=1)).replace(day=1)
    return None


def _read(m: re.Match[str], text: str, today: date) -> tuple[date, date] | None:
    g = m.groupdict()
    year = int(g["year"]) if g.get("year") else None
    if g.get("a"):
        day, month = int(g["a"]), int(g["b"])
        if month > 12:  # only month/day/year makes sense
            day, month = month, day
        found = _day(year, month, day, today)
        return (found, found) if found else None
    if g.get("monum"):
        found = _day(year, int(g["monum"]), int(g["day"]), today)
        return (found, found) if found else None
    if not g.get("mon"):
        found = _this_or_last_month(int(g["day"]), today)
        return (found, found) if found else None
    clear = g["ord"] or year or g["day0"] or _BEFORE_DATE_RE.search(text[:m.start()])
    if g["mon"] in _VERB_MONTHS and not clear:
        return None
    last = _day(year, _MONTHS[g["mon"]], int(g["day"]), today)
    if last is None:
        return None
    first = _day(last.year, last.month, int(g["day0"]), today) if g["day0"] else last
    return (first, last) if first and first <= last else None


def show(day: date) -> str:
    return f"{day.day} {day:%B %Y} ({day.isoformat()})"


def find_dates(text: str, today: date) -> DateRange | None:
    """The calendar date or date range named in a question, or None."""
    low = text.lower()
    if len(low) != len(text):  # a few characters change length in lower case; positions must stay valid
        text = low
    found: list[tuple[int, int, date, date]] = []
    for pattern in _PATTERNS:
        for m in pattern.finditer(low):
            days = _read(m, low, today)
            if days and not any(m.start() < e and s < m.end() for s, e, _, _ in found):
                found.append((m.start(), m.end(), *days))
    if not found:
        return None
    found.sort()
    start, end, first, last = found[0]
    if len(found) > 1 and _JOIN_RE.fullmatch(low[end:found[1][0]]):
        s2, e2, first2, last2 = found[1]
        if first > last2 and str(first.year) not in low[start:end]:  # "28 december to 2 january 2026"
            try:
                first = first.replace(year=first.year - 1)
            except ValueError:
                pass
        if first <= last2:
            end, last = e2, last2
    before = _BEFORE_DATE_RE.search(low[:start])
    word = before.group(1) if before else ""
    rest = f"{text[:before.start() if before else start]} {text[end:]}"
    if first == last:
        if word == "since" or (word == "from" and not re.match(r"\s*(?:to|until|till)\b", low[end:])):
            return DateRange(first, None, f"since {show(first)}", rest)
        if word == "after":
            return DateRange(first + timedelta(days=1), None, f"after {show(first)}", rest)
        if word == "before":
            return DateRange(None, first - timedelta(days=1), f"before {show(first)}", rest)
        if word in ("until", "till", "by"):
            return DateRange(None, first, f"until {show(first)}", rest)
        return DateRange(first, first, f"on {show(first)}", rest)
    return DateRange(first, last, f"from {show(first)} to {show(last)}", rest)


def day_start(day: date, tz: tzinfo) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=tz)


def bound(value: datetime | str | None, tz: tzinfo, until: bool = False) -> datetime | None:
    """A since/until argument as an aware datetime. A value without an offset is in the team's time zone.

    A date alone means its start for `since` and its end for `until`, so since = until = one date is that day.
    """
    if value is None:
        return None
    if isinstance(value, str):
        raw = value.strip()
        try:
            day = date.fromisoformat(raw)
        except ValueError:
            pass
        else:
            return day_start(day + timedelta(days=1) if until else day, tz)
        try:
            value = datetime.fromisoformat(raw[:-1] + "+00:00" if raw[-1:] in ("Z", "z") else raw)
        except ValueError as exc:
            raise ValueError(f"invalid date or time {raw!r}: use 2026-12-13 or 2026-12-13T09:30:00") from exc
    return value if value.tzinfo else value.replace(tzinfo=tz)


def in_zone(ts: str | None, tz: tzinfo) -> datetime | None:
    """A stored UTC timestamp in the team's time zone."""
    return bound(ts, tz).astimezone(tz) if ts else None
