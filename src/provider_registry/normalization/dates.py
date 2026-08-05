"""Date parsing for heterogeneous registry extracts.

Ambiguity is reported, not guessed. ``03/04/1975`` is 3 April in Canadian and
British convention and 4 March in American convention; registry extracts contain
both. When a value is genuinely ambiguous this module returns the ISO-preferred
interpretation *and* flags it, so downstream comparison can fall back to
year-only agreement instead of asserting a false day-level mismatch.

Date of birth in particular
---------------------------
No Canadian public provider register publishes date of birth. One provincial
college states directly that its register "does not include ... the physician's
personal email address or birthdate", and a live pull of its search payload
returned seventeen fields, none of them a birth date. The one national holding
that does carry a birth attribute holds only *year of birth* and is restricted to
regulators.

Any DOB in this system therefore arrived from a payer, credentialing or HR feed,
is sparse, and is higher-sensitivity personal information than the rest of the
record. :func:`parse_date` treats it like any other date; the matcher is
responsible for never inferring identity from two absent values.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime

from .text import clean_str

_ISO_RE = re.compile(r"^(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})$")
_DMY_RE = re.compile(r"^(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})$")
_YEAR_ONLY_RE = re.compile(r"^(\d{4})$")
_YEAR_MONTH_RE = re.compile(r"^(\d{4})[-/.](\d{1,2})$")
_TEXT_MONTH_RE = re.compile(
    r"^(\d{1,2})?\s*([A-Za-z]{3,12})\.?\s*(\d{1,2})?,?\s*(\d{4})$"
)

_MONTHS = {
    "jan": 1, "january": 1, "janvier": 1,
    "feb": 2, "february": 2, "fevrier": 2, "fev": 2,
    "mar": 3, "march": 3, "mars": 3,
    "apr": 4, "april": 4, "avril": 4, "avr": 4,
    "may": 5, "mai": 5,
    "jun": 6, "june": 6, "juin": 6,
    "jul": 7, "july": 7, "juillet": 7, "juil": 7,
    "aug": 8, "august": 8, "aout": 8, "ao": 8,
    "sep": 9, "sept": 9, "september": 9, "septembre": 9,
    "oct": 10, "october": 10, "octobre": 10,
    "nov": 11, "november": 11, "novembre": 11,
    "dec": 12, "december": 12, "decembre": 12,
}

#: Plausible bounds for a provider's date of birth or a registration date.
MIN_YEAR = 1900
MAX_YEAR = 2100


@dataclass(frozen=True, slots=True)
class PartialDate:
    """A date that may be known only to year or year-month precision."""

    year: int | None = None
    month: int | None = None
    day: int | None = None
    #: True when day and month could be transposed (an ``NN/NN/YYYY`` input where
    #: both components are 12 or lower).
    ambiguous_day_month: bool = False
    raw: str = ""

    @property
    def is_empty(self) -> bool:
        return self.year is None

    @property
    def precision(self) -> str:
        if self.year is None:
            return "none"
        if self.month is None:
            return "year"
        if self.day is None:
            return "month"
        return "day"

    def to_date(self) -> date | None:
        """Return a full :class:`datetime.date`, or ``None`` if not day-precise."""
        if self.year is None or self.month is None or self.day is None:
            return None
        try:
            return date(self.year, self.month, self.day)
        except ValueError:
            return None

    def to_iso(self) -> str:
        if self.year is None:
            return ""
        if self.month is None:
            return f"{self.year:04d}"
        if self.day is None:
            return f"{self.year:04d}-{self.month:02d}"
        return f"{self.year:04d}-{self.month:02d}-{self.day:02d}"

    def transposed(self) -> PartialDate | None:
        """Return the day/month-swapped reading, when one exists."""
        if not self.ambiguous_day_month or self.month is None or self.day is None:
            return None
        try:
            date(self.year or MIN_YEAR, self.day, self.month)
        except ValueError:
            return None
        return PartialDate(
            year=self.year,
            month=self.day,
            day=self.month,
            ambiguous_day_month=True,
            raw=self.raw,
        )


EMPTY_DATE = PartialDate()


def _valid_year(year: int) -> bool:
    return MIN_YEAR <= year <= MAX_YEAR


def parse_date(value: object) -> PartialDate:
    """Parse a date from arbitrary registry input.

    >>> parse_date("1975-03-12").to_iso()
    '1975-03-12'
    >>> parse_date("12/03/1975").to_iso()
    '1975-03-12'
    >>> parse_date("12/03/1975").ambiguous_day_month
    True
    >>> parse_date("09 Apr 2013").to_iso()
    '2013-04-09'
    >>> parse_date("2009").precision
    'year'
    """
    if isinstance(value, datetime):
        return PartialDate(value.year, value.month, value.day, raw=value.isoformat())
    if isinstance(value, date):
        return PartialDate(value.year, value.month, value.day, raw=value.isoformat())

    text = clean_str(value)
    if not text:
        return EMPTY_DATE

    # Drop a time component if present.
    text = re.split(r"[T ]", text, maxsplit=1)[0] if _looks_like_timestamp(text) else text

    match = _ISO_RE.match(text)
    if match:
        year, month, day = (int(g) for g in match.groups())
        if _valid_year(year) and _is_valid(year, month, day):
            return PartialDate(year, month, day, raw=text)
        return EMPTY_DATE

    match = _DMY_RE.match(text)
    if match:
        first, second, year = (int(g) for g in match.groups())
        if not _valid_year(year):
            return EMPTY_DATE
        # Canadian and British convention is day first.
        if _is_valid(year, second, first):
            return PartialDate(
                year, second, first, ambiguous_day_month=first <= 12 and second <= 12, raw=text
            )
        if _is_valid(year, first, second):
            return PartialDate(year, first, second, raw=text)
        return EMPTY_DATE

    match = _YEAR_MONTH_RE.match(text)
    if match:
        year, month = int(match.group(1)), int(match.group(2))
        if _valid_year(year) and 1 <= month <= 12:
            return PartialDate(year, month, raw=text)
        return EMPTY_DATE

    match = _YEAR_ONLY_RE.match(text)
    if match:
        year = int(match.group(1))
        return PartialDate(year, raw=text) if _valid_year(year) else EMPTY_DATE

    match = _TEXT_MONTH_RE.match(text)
    if match:
        leading_day, month_name, trailing_day, year_text = match.groups()
        month = _MONTHS.get(month_name.lower().rstrip("."))
        if month is None:
            return EMPTY_DATE
        year = int(year_text)
        if not _valid_year(year):
            return EMPTY_DATE
        day_text = leading_day or trailing_day
        if day_text is None:
            return PartialDate(year, month, raw=text)
        day = int(day_text)
        if _is_valid(year, month, day):
            return PartialDate(year, month, day, raw=text)
        return PartialDate(year, month, raw=text)

    return EMPTY_DATE


def _looks_like_timestamp(text: str) -> bool:
    return bool(re.search(r"[T ]\d{1,2}:\d{2}", text))


def _is_valid(year: int, month: int, day: int) -> bool:
    try:
        date(year, month, day)
    except ValueError:
        return False
    return True


def parse_optional_date(value: object) -> date | None:
    """Parse a value into a full date, or ``None`` if not day-precise."""
    return parse_date(value).to_date()


def periods_overlap(
    start_a: date | None,
    end_a: date | None,
    start_b: date | None,
    end_b: date | None,
) -> bool:
    """True when two half-open tenure periods overlap.

    An open end (``None``) means "still current". Two periods with no dates at
    all are treated as overlapping, because absence of tenure data must not
    suppress otherwise valid location evidence.
    """
    if start_a is None and end_a is None and start_b is None and end_b is None:
        return True
    lower_a = start_a or date(MIN_YEAR, 1, 1)
    upper_a = end_a or date(MAX_YEAR, 12, 31)
    lower_b = start_b or date(MIN_YEAR, 1, 1)
    upper_b = end_b or date(MAX_YEAR, 12, 31)
    return lower_a <= upper_b and lower_b <= upper_a


__all__ = [
    "EMPTY_DATE",
    "MAX_YEAR",
    "MIN_YEAR",
    "PartialDate",
    "parse_date",
    "parse_optional_date",
    "periods_overlap",
]
