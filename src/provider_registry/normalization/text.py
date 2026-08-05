"""Low-level text normalisation primitives.

The single most consequential function here is :func:`fold_accents`. A naive
"strip everything that is not alphanumeric" normaliser deletes standalone
combining characters and mangles French-Canadian surnames -- ``Côté`` must fold
to ``cote``, never to ``ct``. Getting this wrong mis-blocks a large fraction of
Quebec and francophone Ontario providers, who are exactly the population most
likely to appear in multiple registries with inconsistent accenting. Live register
data contains both ``Québec`` and ``Quebec`` in one field of one result set, and
facility names such as ``Hopital Pierre Boucher`` alongside ``Hôpital Montfort``.
"""

from __future__ import annotations

import re
import unicodedata

#: Characters that behave as word separators inside names and addresses. Live
#: data contains hyphens with surrounding spaces (``Tremblay - St Aubin``), so a
#: hyphen must be treated as a separator rather than a deletable character.
_SEPARATORS = re.compile(r"[\s\-\u2010-\u2015_/\\.,;:()\[\]{}]+")
_NON_ALNUM_SPACE = re.compile(r"[^0-9A-Za-z ]+")
_MULTI_SPACE = re.compile(r"\s+")

#: Unicode ligatures and typographic characters that decomposition leaves alone.
_TRANSLITERATIONS = {
    "æ": "ae",
    "Æ": "AE",
    "œ": "oe",
    "Œ": "OE",
    "ø": "o",
    "Ø": "O",
    "ß": "ss",
    "đ": "d",
    "Đ": "D",
    "ł": "l",
    "Ł": "L",
    "þ": "th",
    "Þ": "TH",
    "ð": "d",
    "Ð": "D",
    "ı": "i",
    "\u2019": "'",  # right single quotation mark
    "\u2018": "'",
    "\u02bc": "'",  # modifier letter apostrophe
    "\u00b4": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00a0": " ",  # non-breaking space
    "\u2013": "-",  # en dash
    "\u2014": "-",  # em dash
    "\u2011": "-",  # non-breaking hyphen
}

_TRANSLATION_TABLE = str.maketrans(_TRANSLITERATIONS)


def fold_accents(value: str | None) -> str:
    """Remove diacritics while preserving the underlying letters.

    Uses NFD decomposition then drops combining marks, so ``é`` becomes ``e``
    rather than being deleted. Ligatures that have no decomposition are
    transliterated explicitly.

    >>> fold_accents("Côté")
    'Cote'
    >>> fold_accents("Lévesque")
    'Levesque'
    >>> fold_accents("Hôpital Montfort")
    'Hopital Montfort'
    """
    if not value:
        return ""
    translated = value.translate(_TRANSLATION_TABLE)
    decomposed = unicodedata.normalize("NFD", translated)
    without_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return unicodedata.normalize("NFC", without_marks)


def squash_whitespace(value: str | None) -> str:
    """Collapse runs of whitespace and trim.

    Live register data contains multiple internal spaces between given names
    (``Tremblay, Robert   Aime``) and trailing padding on province and postal
    values (``'Ontario                       '``), so this must run before any
    tokenisation.
    """
    if not value:
        return ""
    return _MULTI_SPACE.sub(" ", value.replace("\t", " ").replace("\n", " ")).strip()


def normalize_key(value: str | None) -> str:
    """Produce a comparison key: accent-folded, lowercase, alphanumeric + spaces.

    Separators (hyphens, periods, slashes) become spaces so that
    ``Tremblay - St Aubin`` and ``Tremblay-St. Aubin`` yield the same key.

    >>> normalize_key("Tremblay - St Aubin")
    'tremblay st aubin'
    >>> normalize_key("O'Connor")
    'oconnor'
    """
    if not value:
        return ""
    folded = fold_accents(value)
    # Apostrophes join rather than separate: O'Connor -> oconnor.
    folded = folded.replace("'", "")
    spaced = _SEPARATORS.sub(" ", folded)
    cleaned = _NON_ALNUM_SPACE.sub(" ", spaced)
    return squash_whitespace(cleaned).lower()


def compact_key(value: str | None) -> str:
    """Alphanumeric-only lowercase key with all separators removed.

    >>> compact_key("Tremblay - St Aubin")
    'tremblaystaubin'
    """
    return normalize_key(value).replace(" ", "")


def normalize_upper(value: str | None) -> str:
    """Accent-folded uppercase alphanumeric-and-space form, for addresses."""
    return normalize_key(value).upper()


def tokens(value: str | None) -> list[str]:
    """Split a value into normalised comparison tokens."""
    key = normalize_key(value)
    return key.split() if key else []


def is_blank(value: object) -> bool:
    """True for ``None``, empty strings, whitespace and common null sentinels.

    Registry extracts encode absence in many ways. Treating a literal ``"NULL"``
    or ``"No Information Available"`` as a real value creates spurious agreement
    between two records that both simply lack the field.
    """
    if value is None:
        return True
    if isinstance(value, float):
        # NaN, as produced by spreadsheet and dataframe exports.
        return value != value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return True
        return stripped.casefold() in _NULL_SENTINELS
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    return False


_NULL_SENTINELS = frozenset(
    {
        "null",
        "none",
        "nil",
        "n/a",
        "na",
        "n.a.",
        "-",
        "--",
        "unknown",
        "not available",
        "no information available",
        "no information",
        "not applicable",
        "not provided",
        "no former name",
        "none listed",
        "tbd",
        "#n/a",
        "nan",
    }
)


def clean_str(value: object) -> str:
    """Coerce an arbitrary source value into a trimmed string, blanks to ``""``.

    Accepts non-string input because CSV, JSON and spreadsheet readers all
    produce different types for the same logical field. The original proof of
    concept called ``.upper()`` directly on source values and raised
    ``AttributeError`` on any numeric or missing cell.
    """
    if is_blank(value):
        return ""
    if isinstance(value, str):
        return squash_whitespace(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return squash_whitespace(str(value))


def truncate(value: str, limit: int) -> str:
    """Trim a string to fit a database column without raising."""
    return value if len(value) <= limit else value[:limit]


__all__ = [
    "clean_str",
    "compact_key",
    "fold_accents",
    "is_blank",
    "normalize_key",
    "normalize_upper",
    "squash_whitespace",
    "tokens",
    "truncate",
]
