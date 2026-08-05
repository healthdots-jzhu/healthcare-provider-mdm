"""Practice address parsing and normalisation.

Facility-name hoisting
----------------------
In a live sample of a provincial physician register, **16% of records had a
``street1`` that was not a street at all** -- it held a facility name such as
``Guelph General Hospital``, ``UHN Toronto General Hospital``, ``Health Sciences
North`` or ``Hopital Pierre Boucher``, with the actual civic address pushed down
into ``street2``:

.. code-block:: text

    street1: Guelph General Hospital     <- facility name
    street2: 115 Delhi Street            <- actual civic address
    city:    Guelph   province: Ontario  postal: N1E 4J4

A parser that assigns ``street1`` to the street field loses the civic address
entirely and then compares two records on a hospital name. This module detects
facility-name lines and hoists them into a dedicated field, so the street
comparison operates on ``115 Delhi Street``.

Address lines are also genuinely multi-line: 20 of 138 sampled records used a
third or fourth address line, and ``street1`` values include bare unit
designators (``Suite 420``) and lowercase civic addresses
(``unit c-142 Progress Crescent``).

Primary-address reliability
---------------------------
30% of sampled records carried a published flag indicating that the primary
address on file is *not* a practice location. Where a source exposes such a flag
it is preserved on the location so downstream matching can discount it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..reference.enums import Jurisdiction, LocationRole
from ..reference.vocabularies import canonical_jurisdiction
from .phone import EMPTY_PHONE, PhoneNumber, normalize_phone
from .postal import (
    EMPTY_POSTAL,
    POSTAL_CODE_SEARCH_RE,
    PostalCode,
    normalize_postal_code,
)
from .text import clean_str, fold_accents, normalize_key, normalize_upper, squash_whitespace

#: Canada Post street-type abbreviations, plus the French forms and directional
#: suffixes. Mapping to a single canonical token is what makes
#: ``123 King Street West`` and ``123 King St W`` compare as identical.
STREET_TYPE_MAP: dict[str, str] = {
    "STREET": "ST",
    "STREETS": "ST",
    "ST": "ST",
    "STR": "ST",
    "RUE": "RUE",
    "AVENUE": "AVE",
    "AVE": "AVE",
    "AV": "AVE",
    "BOULEVARD": "BLVD",
    "BOUL": "BLVD",
    "BLVD": "BLVD",
    "BLV": "BLVD",
    "ROAD": "RD",
    "RD": "RD",
    "DRIVE": "DR",
    "DRIV": "DR",
    "DR": "DR",
    "COURT": "CRT",
    "CRT": "CRT",
    "CT": "CRT",
    "CTR": "CTR",
    "CRESCENT": "CRES",
    "CRES": "CRES",
    "CIRCLE": "CIR",
    "CIR": "CIR",
    "LANE": "LANE",
    "LN": "LANE",
    "PLACE": "PL",
    "PL": "PL",
    "PLACES": "PL",
    "TERRACE": "TERR",
    "TERR": "TERR",
    "TRAIL": "TRL",
    "TRL": "TRL",
    "WAY": "WAY",
    "GROVE": "GRV",
    "GRV": "GRV",
    "GARDENS": "GDNS",
    "GDNS": "GDNS",
    "HEIGHTS": "HTS",
    "HTS": "HTS",
    "HIGHWAY": "HWY",
    "HWY": "HWY",
    "PARKWAY": "PKY",
    "PKWY": "PKY",
    "PKY": "PKY",
    "SQUARE": "SQ",
    "SQ": "SQ",
    "CHEMIN": "CH",
    "CH": "CH",
    "PROMENADE": "PROM",
    "PROM": "PROM",
    "MONTEE": "MTEE",
    "MTEE": "MTEE",
    "RANG": "RANG",
    "COTE": "COTE",
    "CONCESSION": "CONC",
    "CONC": "CONC",
    "LINE": "LINE",
    "BYPASS": "BYPASS",
    "EXPRESSWAY": "EXPY",
    "CLOSE": "CLOSE",
    "GATE": "GATE",
    "MEWS": "MEWS",
    "PATH": "PATH",
    "RIDGE": "RIDGE",
    "VIEW": "VIEW",
    "WALK": "WALK",
    "GREEN": "GREEN",
    "BAY": "BAY",
    "POINT": "PT",
    "PT": "PT",
}

DIRECTION_MAP: dict[str, str] = {
    "NORTH": "N",
    "NORD": "N",
    "N": "N",
    "SOUTH": "S",
    "SUD": "S",
    "S": "S",
    "EAST": "E",
    "EST": "E",
    "E": "E",
    "WEST": "W",
    "OUEST": "W",
    "O": "W",
    "W": "W",
    "NORTHEAST": "NE",
    "NE": "NE",
    "NORTHWEST": "NW",
    "NW": "NW",
    "SOUTHEAST": "SE",
    "SE": "SE",
    "SOUTHWEST": "SW",
    "SW": "SW",
}

#: Unit designators. Canada Post prefers ``UNIT`` and prohibits ``#``.
UNIT_KEYWORDS: dict[str, str] = {
    "UNIT": "UNIT",
    "UNITE": "UNIT",
    "SUITE": "UNIT",
    "STE": "UNIT",
    "BUREAU": "UNIT",
    "APARTMENT": "UNIT",
    "APT": "UNIT",
    "APP": "UNIT",
    "ROOM": "UNIT",
    "RM": "UNIT",
    "OFFICE": "UNIT",
    "FLOOR": "FL",
    "FL": "FL",
    "LEVEL": "FL",
    "ETAGE": "FL",
    "PENTHOUSE": "PH",
    "PH": "PH",
    "BUILDING": "BLDG",
    "BLDG": "BLDG",
    "TOWER": "TOWER",
    "WING": "WING",
    "PO": "PO",
    "BOX": "BOX",
}

#: Tokens that mark a line as an institution rather than a civic address.
FACILITY_KEYWORDS = frozenset(
    {
        "HOSPITAL",
        "HOPITAL",
        "CENTRE",
        "CENTER",
        "CLINIC",
        "CLINIQUE",
        "INSTITUTE",
        "INSTITUT",
        "HEALTH",
        "SANTE",
        "SCIENCES",
        "CAMPUS",
        "SITE",
        "PAVILION",
        "PAVILLON",
        "CARE",
        "SOINS",
        "MEDICAL",
        "MEDICINE",
        "CANCER",
        "CHILDRENS",
        "MEMORIAL",
        "GENERAL",
        "REGIONAL",
        "UNIVERSITY",
        "UNIVERSITE",
        "COLLEGE",
        "FOUNDATION",
        "NETWORK",
        "CORPORATION",
        "PROGRAM",
        "PHARMACY",
        "PHARMACIE",
        "LABORATORY",
        "REHABILITATION",
        "REHAB",
        "MANOR",
        "LODGE",
        "RESIDENCE",
        "CHU",
        "CHUM",
        "CHUS",
        "CISSS",
        "CIUSSS",
        "CLSC",
        "UHN",
    }
)

_PO_BOX_RE = re.compile(r"\b(?:PO|P\.?O\.?)\s*BOX\s*(\w+)", re.IGNORECASE)
_LEADING_NUMBER_RE = re.compile(r"^(\d+[A-Z]?(?:\s*-\s*\d+[A-Z]?)?)\b")
_UNIT_PREFIX_RE = re.compile(
    r"^(?:{})\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-]*)\b".format("|".join(sorted(UNIT_KEYWORDS)))
)
_UNIT_SUFFIX_RE = re.compile(
    r"\b(?:{})\s*[:#\-]?\s*([A-Z0-9][A-Z0-9\-]*)\s*$".format("|".join(sorted(UNIT_KEYWORDS)))
)
_HYPHEN_UNIT_RE = re.compile(r"^([A-Z0-9]+)\s*-\s*(\d+)\s+(.*)$")


def normalize_address_line(value: object) -> str:
    """Uppercase, accent-fold and canonicalise street-type and direction tokens.

    Canada Post prohibits the ``#`` symbol, so it is expanded to ``UNIT``.

    >>> normalize_address_line("123 King Street West")
    '123 KING ST W'
    >>> normalize_address_line("10 O'Connor St.")
    '10 OCONNOR ST'
    """
    text = clean_str(value)
    if not text:
        return ""
    upper = fold_accents(text).upper().replace("#", " UNIT ")
    upper = normalize_upper(upper)
    if not upper:
        return ""
    out: list[str] = []
    for token in upper.split():
        mapped = UNIT_KEYWORDS.get(token) or STREET_TYPE_MAP.get(token) or DIRECTION_MAP.get(token)
        out.append(mapped or token)
    return " ".join(out)


def looks_like_facility_line(value: object) -> bool:
    """True when an address line names an institution rather than a civic address.

    The heuristic requires both that the line does not begin with a digit and
    that it contains a facility keyword, so ``Suite 420`` and ``115 Delhi
    Street`` are not misclassified.

    >>> looks_like_facility_line("Guelph General Hospital")
    True
    >>> looks_like_facility_line("115 Delhi Street")
    False
    >>> looks_like_facility_line("Suite 420")
    False
    """
    text = clean_str(value)
    if not text:
        return False
    normalised = normalize_address_line(text)
    if not normalised:
        return False
    if normalised[0].isdigit():
        return False
    parts = set(normalised.split())
    if parts & FACILITY_KEYWORDS:
        return True
    # A line consisting solely of a unit designator is not a facility.
    return False


@dataclass(frozen=True, slots=True)
class Address:
    """A normalised practice address."""

    role: LocationRole = LocationRole.PRIMARY
    facility_name: str = ""
    facility_key: str = ""
    #: Civic address without unit, e.g. ``123 KING ST W``.
    street: str = ""
    unit: str = ""
    unit_type: str = ""
    po_box: str = ""
    city: str = ""
    city_key: str = ""
    jurisdiction: Jurisdiction | None = None
    jurisdiction_raw: str = ""
    postal: PostalCode = EMPTY_POSTAL
    phone: PhoneNumber = EMPTY_PHONE
    fax: PhoneNumber = EMPTY_PHONE
    #: True when the source flags this address as not a practice location.
    not_in_practice: bool = False
    #: Extra address lines that were neither a facility name nor the civic line.
    extra_lines: tuple[str, ...] = field(default=())
    raw_lines: tuple[str, ...] = field(default=())

    @property
    def is_empty(self) -> bool:
        return not (self.street or self.facility_name or self.po_box or self.postal.normalised)

    @property
    def street_with_unit(self) -> str:
        """Comparison key including the unit, for exact-suite matching."""
        if self.unit:
            return f"{self.street} {self.unit_type or 'UNIT'} {self.unit}".strip()
        return self.street

    @property
    def locality_key(self) -> str:
        """City plus province plus postal, the coarse geographic key."""
        parts = [self.city_key, self.jurisdiction.value if self.jurisdiction else "", self.postal.normalised]
        return "|".join(p for p in parts if p)

    @property
    def comparison_key(self) -> str:
        """Full normalised address key excluding unit and facility name."""
        parts = [self.street or self.po_box, self.city_key,
                 self.jurisdiction.value if self.jurisdiction else "", self.postal.normalised]
        return "|".join(p for p in parts if p)

    def to_display(self) -> str:
        """Render a human-readable single-line address."""
        segments: list[str] = []
        if self.facility_name:
            segments.append(self.facility_name)
        street_part = self.street
        if self.unit:
            street_part = f"{self.unit_type or 'Unit'} {self.unit}, {street_part}".strip(", ")
        if street_part:
            segments.append(street_part)
        if self.po_box:
            segments.append(f"PO Box {self.po_box}")
        tail = " ".join(
            p
            for p in (
                self.city,
                self.jurisdiction.value if self.jurisdiction else self.jurisdiction_raw,
                self.postal.formatted,
            )
            if p
        )
        if tail:
            segments.append(tail)
        return ", ".join(segments)


EMPTY_ADDRESS = Address()


def _extract_unit(normalised_line: str) -> tuple[str, str, str]:
    """Pull a unit designator out of a normalised civic line.

    Returns ``(street, unit, unit_type)``. Handles the Canada Post preferred
    ``12-345 Main St`` hyphenated form as well as prefix and suffix designators.
    """
    line = normalised_line.strip()
    if not line:
        return "", "", ""

    match = _UNIT_PREFIX_RE.match(line)
    if match:
        keyword = line.split(maxsplit=1)[0]
        unit_type = UNIT_KEYWORDS.get(keyword, "UNIT")
        remainder = line[match.end() :].strip(" ,-")
        if unit_type in {"PO", "BOX"}:
            return remainder, "", ""
        if remainder:
            return remainder, match.group(1), unit_type
        # The whole line was just "SUITE 420" with no street.
        return "", match.group(1), unit_type

    match = _UNIT_SUFFIX_RE.search(line)
    if match:
        keyword_match = re.search(
            r"\b({})\b".format("|".join(sorted(UNIT_KEYWORDS))), line[match.start() :]
        )
        unit_type = UNIT_KEYWORDS.get(keyword_match.group(1), "UNIT") if keyword_match else "UNIT"
        street = line[: match.start()].strip(" ,-")
        return street, match.group(1), unit_type

    # Canada Post preferred form: unit number, hyphen, street number, street.
    match = _HYPHEN_UNIT_RE.match(line)
    if match:
        return f"{match.group(2)} {match.group(3)}".strip(), match.group(1), "UNIT"

    return line, "", ""


def build_address(
    *,
    lines: list[object] | tuple[object, ...] | None = None,
    street: object = None,
    unit: object = None,
    city: object = None,
    province: object = None,
    postal: object = None,
    phone: object = None,
    fax: object = None,
    facility_name: object = None,
    role: LocationRole = LocationRole.PRIMARY,
    not_in_practice: bool = False,
    one_line: object = None,
) -> Address:
    """Build a normalised :class:`Address` from structured or free-text input.

    ``lines`` accepts an ordered list of address lines (``street1``..``street4``);
    the first line that looks like a facility name is hoisted, and the first line
    that looks like a civic address becomes the street.
    """
    raw_lines_in: list[str] = []
    if lines:
        raw_lines_in.extend(clean_str(line) for line in lines)
    explicit_street = clean_str(street)
    if explicit_street:
        raw_lines_in.append(explicit_street)
    explicit_unit = clean_str(unit)
    raw_lines_in = [line for line in raw_lines_in if line]

    city_text = clean_str(city)
    province_text = clean_str(province)
    postal_value = postal
    facility_text = clean_str(facility_name)

    # A single free-text address supplies everything at once.
    if one_line is not None and clean_str(one_line):
        parsed = parse_one_line_address(clean_str(one_line))
        raw_lines_in = raw_lines_in or list(parsed.raw_lines)
        if not raw_lines_in and parsed.street:
            raw_lines_in = [parsed.street]
        city_text = city_text or parsed.city
        province_text = province_text or parsed.jurisdiction_raw
        if postal_value is None or not clean_str(postal_value):
            postal_value = parsed.postal.normalised
        facility_text = facility_text or parsed.facility_name
        if not explicit_unit and parsed.unit:
            explicit_unit = f"{parsed.unit_type} {parsed.unit}"

    # Hoist facility-name lines out of the civic address lines.
    facility_lines: list[str] = []
    civic_lines: list[str] = []
    for line in raw_lines_in:
        if looks_like_facility_line(line) and not civic_lines:
            facility_lines.append(line)
        else:
            civic_lines.append(line)
    if not facility_text and facility_lines:
        facility_text = facility_lines[0]

    po_box = ""
    street_norm = ""
    unit_value = ""
    unit_type = ""
    extra: list[str] = []

    for line in civic_lines:
        normalised = normalize_address_line(line)
        if not normalised:
            continue
        box_match = _PO_BOX_RE.search(line)
        if box_match and not _LEADING_NUMBER_RE.match(normalised):
            po_box = po_box or box_match.group(1).upper()
            continue
        candidate_street, candidate_unit, candidate_unit_type = _extract_unit(normalised)
        if candidate_unit and not unit_value:
            unit_value, unit_type = candidate_unit, candidate_unit_type
        if candidate_street and not street_norm:
            street_norm = candidate_street
        elif candidate_street:
            extra.append(candidate_street)

    # An explicit unit field overrides one parsed out of the street line.
    if explicit_unit:
        explicit_norm = normalize_address_line(explicit_unit)
        parsed_street, parsed_unit, parsed_unit_type = _extract_unit(explicit_norm)
        if parsed_unit:
            unit_value, unit_type = parsed_unit, parsed_unit_type or "UNIT"
        elif explicit_norm and not parsed_street.strip().isdigit():
            unit_value = unit_value or explicit_norm
            unit_type = unit_type or "UNIT"
        else:
            unit_value = unit_value or explicit_norm
            unit_type = unit_type or "UNIT"

    postal_code = normalize_postal_code(postal_value)
    jurisdiction = canonical_jurisdiction(province_text)
    if jurisdiction is None and postal_code.jurisdiction is not None:
        jurisdiction = postal_code.jurisdiction

    return Address(
        role=role,
        facility_name=squash_whitespace(facility_text),
        facility_key=normalize_key(facility_text),
        street=street_norm,
        unit=unit_value,
        unit_type=unit_type,
        po_box=po_box,
        city=squash_whitespace(city_text),
        city_key=normalize_key(city_text),
        jurisdiction=jurisdiction,
        jurisdiction_raw=province_text,
        postal=postal_code,
        phone=normalize_phone(phone),
        fax=normalize_phone(fax),
        not_in_practice=bool(not_in_practice),
        extra_lines=tuple(extra),
        raw_lines=tuple(raw_lines_in),
    )


def parse_one_line_address(text: str | None) -> Address:
    """Parse a single-line Canadian address into components.

    Robust to a leading unit segment and to a facility-name segment, both of
    which a naive positional split mis-assigns:

    >>> parse_one_line_address("Suite 400, 123 King St W, Toronto, ON M5G 1X8").street
    '123 KING ST W'
    >>> parse_one_line_address("123 King St W., Toronto, Ontario M5G 1X8").city
    'Toronto'
    """
    raw = clean_str(text)
    if not raw:
        return EMPTY_ADDRESS

    # Locate and excise the postal code by span. Matching on the *reconstructed*
    # value fails whenever the source spacing differs from the canonical form, so
    # the match offsets from the original text are the only reliable handle.
    postal_code = EMPTY_POSTAL
    working = raw
    postal_matches = list(POSTAL_CODE_SEARCH_RE.finditer(fold_accents(raw).upper()))
    if postal_matches:
        match = postal_matches[-1]
        postal_code = normalize_postal_code(match.group(1) + match.group(2))
        working = f"{raw[: match.start()]} {raw[match.end() :]}"

    segments = [seg.strip(" .,") for seg in working.split(",")]
    segments = [seg for seg in segments if seg]

    facility = ""
    unit_segment = ""
    civic_segments: list[str] = []
    for segment in segments:
        normalised = normalize_address_line(segment)
        if not normalised:
            continue
        if looks_like_facility_line(segment) and not civic_segments and not facility:
            facility = segment
            continue
        # A segment that is only a unit designator (e.g. "Suite 400").
        stripped_street, stripped_unit, _ = _extract_unit(normalised)
        if stripped_unit and not stripped_street and not unit_segment:
            unit_segment = segment
            continue
        civic_segments.append(segment)

    street_segment = civic_segments[0] if civic_segments else ""
    remaining = civic_segments[1:]

    # The province is whichever trailing segment resolves to a jurisdiction.
    province_text = ""
    city_text = ""
    for segment in reversed(remaining):
        if canonical_jurisdiction(segment) is not None and not province_text:
            province_text = segment
        elif not city_text:
            city_text = segment
    if not city_text and remaining:
        # Province may be glued to the city: "Toronto Ontario".
        candidate = remaining[-1] if not province_text else remaining[0]
        parts = candidate.rsplit(" ", 1)
        if len(parts) == 2 and canonical_jurisdiction(parts[1]) is not None:
            city_text, province_text = parts[0], parts[1]
        else:
            city_text = candidate

    return build_address(
        lines=[street_segment] if street_segment else [],
        unit=unit_segment,
        city=city_text,
        province=province_text,
        postal=postal_code.normalised,
        facility_name=facility,
    )


__all__ = [
    "DIRECTION_MAP",
    "EMPTY_ADDRESS",
    "FACILITY_KEYWORDS",
    "STREET_TYPE_MAP",
    "UNIT_KEYWORDS",
    "Address",
    "build_address",
    "looks_like_facility_line",
    "normalize_address_line",
    "parse_one_line_address",
]
