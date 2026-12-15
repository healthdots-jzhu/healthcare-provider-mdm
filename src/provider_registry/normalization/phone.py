"""Phone number normalisation for the North American Numbering Plan.

Extensions are separated rather than concatenated. The proof of concept
normalised to digits only, which glued an extension onto the subscriber number
and then compared the last seven digits to compensate -- so ``416-000-0101 x220``
and ``416-000-0101`` compared as different numbers while ``905-000-0220`` and
``416-000-0101 x220`` shared a "last 7" suffix by coincidence.

Phone agreement is also weaker identity evidence than it appears. One clinician's
public profile listed a practice phone of ``(888) 888-8888`` and a professional
corporation phone of ``(888) 888-0000`` at the *same* street address, so a single
address can carry several numbers depending on which entity is being described.
Conversely a whole clinic shares one switchboard number, so phone agreement is
evidence of a shared *workplace*, not a shared identity.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_DIGITS = re.compile(r"\d+")
_EXTENSION_RE = re.compile(
    r"(?:\b(?:e?xt?n?|extension|poste|p)\b\.?|[#;]|\bx\b)\s*[:.\-]?\s*(\d{1,7})\s*$",
    re.IGNORECASE,
)

#: NANP area codes and exchange codes must not begin with 0 or 1.
_NANP_RE = re.compile(r"^[2-9]\d{2}[2-9]\d{6}$")

#: Fictitious 555-01xx numbers reserved for documentation and test data. Real
#: registry loads must not treat these as identity evidence, which matters when a
#: whole fixture file shares one placeholder number.
_FICTITIOUS_EXCHANGE_RE = re.compile(r"^\d{3}55501\d{2}$")


@dataclass(frozen=True, slots=True)
class PhoneNumber:
    """A parsed phone number."""

    #: Ten-digit NANP subscriber number with no country code or extension.
    national: str = ""
    #: ``+1XXXXXXXXXX`` when the number is a valid NANP number.
    e164: str = ""
    #: Three-digit numbering plan area code.
    area_code: str = ""
    extension: str = ""
    valid: bool = False
    is_fictitious: bool = False
    raw: str = ""

    @property
    def is_empty(self) -> bool:
        return not self.national

    @property
    def comparison_key(self) -> str:
        """Key for equality comparison: the ten-digit number without extension."""
        return self.national


EMPTY_PHONE = PhoneNumber()


def normalize_phone(value: object) -> PhoneNumber:
    """Parse a phone number, separating any extension.

    >>> normalize_phone("(416) 555-0101 ext. 220").national
    '4165550101'
    >>> normalize_phone("(416) 555-0101 ext. 220").extension
    '220'
    >>> normalize_phone("1-416-555-0101").e164
    '+14165550101'
    >>> normalize_phone("416-555-0101").is_fictitious
    True
    """
    raw = "" if value is None else str(value).strip()
    if not raw:
        return EMPTY_PHONE

    extension = ""
    body = raw
    match = _EXTENSION_RE.search(body)
    if match:
        extension = match.group(1)
        body = body[: match.start()]

    digits = "".join(_DIGITS.findall(body))

    # Strip the NANP country code.
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    elif len(digits) > 11 and digits.startswith("1"):
        # Country code plus an un-delimited extension.
        if not extension:
            extension = digits[11:]
        digits = digits[1:11]
    elif len(digits) > 10 and not extension:
        # Extension concatenated without a separator.
        extension = digits[10:]
        digits = digits[:10]

    if len(digits) != 10:
        # Keep whatever was found so the raw value remains searchable, but mark
        # it invalid so it is never used as match evidence.
        return PhoneNumber(
            national=digits,
            area_code=digits[:3] if len(digits) >= 3 else "",
            extension=extension,
            valid=False,
            raw=raw,
        )

    valid = bool(_NANP_RE.match(digits))
    return PhoneNumber(
        national=digits,
        e164=f"+1{digits}" if valid else "",
        area_code=digits[:3],
        extension=extension,
        valid=valid,
        is_fictitious=bool(_FICTITIOUS_EXCHANGE_RE.match(digits)),
        raw=raw,
    )


def phones_agree(a: PhoneNumber, b: PhoneNumber, *, require_extension: bool = False) -> bool:
    """True when two phone numbers refer to the same line.

    Extensions are compared only when both sides supply one, because a source
    that omits the extension has not asserted that there is none.
    """
    if a.is_empty or b.is_empty:
        return False
    if a.comparison_key != b.comparison_key:
        return False
    if require_extension and a.extension and b.extension:
        return a.extension == b.extension
    return True


__all__ = ["EMPTY_PHONE", "PhoneNumber", "normalize_phone", "phones_agree"]
