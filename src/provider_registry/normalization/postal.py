"""Canadian postal code parsing and validation.

Character classes
-----------------
Postal codes use twenty uppercase letters: ``D``, ``F``, ``I``, ``O``, ``Q`` and
``U`` are never used in any position, and the **first** position additionally
excludes ``W`` and ``Z``.

======== ============== ================== =======
Position Type           Excluded letters   Allowed
======== ============== ================== =======
1        letter         D F I O Q U W Z    18
2        digit          --                 10
3        letter         D F I O Q U        20
4        digit          --                 10
5        letter         D F I O Q U        20
6        digit          --                 10
======== ============== ================== =======

That yields ``18 x 10 x 20 = 3,600`` possible forward sortation areas and
``7.2 million`` possible codes, of which roughly 830,000 are active. Using the
same 20-letter class in position one is a common bug that wrongly accepts codes
beginning ``W`` or ``Z``.

Stability
---------
A postal code is **not** a stable join key. Canada Post "urbanizes" rural codes,
replacing a code whose second character is ``0`` with urban codes, and the
vacated rural code may then be reassigned to a different community or retired.
So a historical record and a current record can carry different postal codes for
the same physical address, and a reassigned code can create spurious agreement
between two unrelated communities. Forward sortation area is therefore used here
only as a cheap blocking key, never as identity evidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..reference.enums import Jurisdiction
from ..reference.vocabularies import jurisdiction_from_postal
from .text import fold_accents

#: 18 letters valid in position 1 (excludes D, F, I, O, Q, U, W, Z).
FIRST_POSITION_LETTERS = "ABCEGHJKLMNPRSTVXY"
#: 20 letters valid in positions 3 and 5 (excludes D, F, I, O, Q, U).
INNER_LETTERS = "ABCEGHJKLMNPRSTVWXYZ"

POSTAL_CODE_RE = re.compile(
    rf"^[{FIRST_POSITION_LETTERS}][0-9][{INNER_LETTERS}][0-9][{INNER_LETTERS}][0-9]$"
)

#: Permissive extractor used to find a postal code embedded in a free-text
#: address line. Allows an optional space or hyphen in the middle even though
#: Canada Post mandates a single space and prohibits hyphens, because source data
#: violates both rules.
POSTAL_CODE_SEARCH_RE = re.compile(
    rf"\b([{FIRST_POSITION_LETTERS}][0-9][{INNER_LETTERS}])[\s\-]?([0-9][{INNER_LETTERS}][0-9])\b",
    re.IGNORECASE,
)

#: Codes that are syntactically valid but are not deliverable street addresses.
#: ``A1A 1A1`` is deliberately absent -- it is a real code in St. John's and must
#: not be treated as a placeholder.
RESERVED_POSTAL_CODES = frozenset(
    {
        "H0H0H0",  # Santa Claus
        "K1A0B1",  # used as an example in Canada Post materials
    }
)

#: Local delivery units with special meaning rather than a street address.
_BUSINESS_REPLY_LDU = "9Z9"
_DISTRIBUTION_FACILITY_LDU = "9Z0"


@dataclass(frozen=True, slots=True)
class PostalCode:
    """A parsed Canadian postal code."""

    #: Six-character uppercase form with no separator, e.g. ``M5G1X8``.
    normalised: str = ""
    #: Canada Post display form with a single space, e.g. ``M5G 1X8``.
    formatted: str = ""
    #: Forward sortation area, the first three characters.
    fsa: str = ""
    #: Local delivery unit, the last three characters.
    ldu: str = ""
    valid: bool = False
    #: True when the second character is ``0``, indicating a wide-area rural
    #: region. A single character gives rural/urban classification with no
    #: geocoding call.
    is_rural: bool = False
    #: True for business reply mail and distribution-facility delivery units.
    is_special_purpose: bool = False
    #: Province or territory implied by the postal district, or ``None`` for the
    #: ``X`` district which Northwest Territories and Nunavut share.
    jurisdiction: Jurisdiction | None = None
    raw: str = ""

    @property
    def is_empty(self) -> bool:
        return not self.normalised


EMPTY_POSTAL = PostalCode()


def normalize_postal_code(value: object) -> PostalCode:
    """Parse and validate a postal code from arbitrary source input.

    Tolerates lowercase, missing or multiple spaces, hyphens, and the trailing
    whitespace padding common in register extracts (``'N1E 4J4     '``).

    >>> normalize_postal_code("m5g1x8").formatted
    'M5G 1X8'
    >>> normalize_postal_code("N1E 4J4     ").fsa
    'N1E'
    >>> normalize_postal_code("W1A 1A1").valid
    False
    >>> normalize_postal_code("K0H 9Z0").is_special_purpose
    True
    """
    raw = "" if value is None else str(value)
    folded = fold_accents(raw).upper()
    compact = re.sub(r"[^A-Z0-9]", "", folded)

    if not compact:
        return PostalCode(raw=raw.strip())

    # Some feeds prefix the country or province; keep the last plausible 6 chars.
    if len(compact) > 6:
        match = POSTAL_CODE_SEARCH_RE.search(folded)
        compact = (match.group(1) + match.group(2)).upper() if match else compact[:6]

    valid = bool(POSTAL_CODE_RE.match(compact))
    fsa = compact[:3]
    ldu = compact[3:6]
    formatted = f"{fsa} {ldu}" if len(compact) == 6 else compact

    return PostalCode(
        normalised=compact,
        formatted=formatted,
        fsa=fsa,
        ldu=ldu,
        valid=valid,
        is_rural=valid and compact[1] == "0",
        is_special_purpose=valid
        and (ldu in (_BUSINESS_REPLY_LDU, _DISTRIBUTION_FACILITY_LDU)
             or compact in RESERVED_POSTAL_CODES),
        jurisdiction=jurisdiction_from_postal(compact) if valid else None,
        raw=raw.strip(),
    )


def extract_postal_code(text: str | None) -> PostalCode:
    """Find the last postal code embedded in a free-text address line.

    The last match is preferred because a street number can coincidentally look
    like part of a postal code, whereas the postal code conventionally terminates
    a Canadian address.
    """
    if not text:
        return EMPTY_POSTAL
    folded = fold_accents(text).upper()
    matches = list(POSTAL_CODE_SEARCH_RE.finditer(folded))
    if not matches:
        return EMPTY_POSTAL
    match = matches[-1]
    return normalize_postal_code(match.group(1) + match.group(2))


def fsa_of(value: object) -> str:
    """Return just the forward sortation area, or ``""``."""
    return normalize_postal_code(value).fsa


def same_fsa(a: object, b: object) -> bool:
    """True when two postal codes share a forward sortation area."""
    fsa_a, fsa_b = fsa_of(a), fsa_of(b)
    return bool(fsa_a) and fsa_a == fsa_b


__all__ = [
    "EMPTY_POSTAL",
    "FIRST_POSITION_LETTERS",
    "INNER_LETTERS",
    "POSTAL_CODE_RE",
    "POSTAL_CODE_SEARCH_RE",
    "RESERVED_POSTAL_CODES",
    "PostalCode",
    "extract_postal_code",
    "fsa_of",
    "normalize_postal_code",
    "same_fsa",
]
