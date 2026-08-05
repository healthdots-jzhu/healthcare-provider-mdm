"""Provider identifier normalisation and namespacing.

The central correction over the proof of concept
------------------------------------------------
The proof of concept compared bare licence strings across registries and treated
equality as decisive identity evidence (``lic_exact == 1 and dob_exact == 1 ->
MATCH``). That is unsound in Canada. A registration number is unique only within
one ``(jurisdiction, profession, college)`` namespace, published by Canada Health
Infoway as a FHIR ``NamingSystem`` under
``https://fhir.infoway-inforoute.ca/NamingSystem/ca-{province}-license-{profession}``.
Physician licence ``12345`` from the Ontario physician namespace and nurse
registration ``12345`` from the Ontario nursing namespace are different people.

So :class:`Identifier` always carries a ``system``, equality is only evaluated
within a system, and :func:`normalize_identifier` synthesises a deterministic
namespace when the source registry is unknown rather than falling back to a
global comparison.

Identifier instability
----------------------
Several Canadian provider identifiers are reassigned during a career, so an
identifier mismatch is weak evidence of non-identity:

* A dentist's 9-digit CDA Unique Identification Number **changes** when they
  become a certified specialist, and is **suspended** on a licence status change.
* One BC college reassigned every licensee a new seven-digit number in June 2026
  when it consolidated its predecessor colleges' databases.
* Provincial billing numbers have a lifecycle independent of the licence.

Only the Medical Identification Number for Canada is assigned once and never
reassigned, even after death -- and it is consent-gated, not public.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from ..reference.colleges import (
    MINC_SYSTEM,
    licence_format_for,
    resolve_naming_system,
)
from ..reference.enums import (
    IdentifierStatus,
    IdentifierType,
    Jurisdiction,
    Profession,
)
from .text import clean_str, fold_accents

#: Prefixes and labels that registry extracts glue onto a licence number and that
#: carry no information: ``ON-12345``, ``CPSO #12345``, ``Lic. 12345``.
_NOISE_PREFIX_RE = re.compile(
    r"^(?:"
    r"CPSO|CPSA|CPSBC|CPSS|CPSM|CPSNB|CPSNS|CPSPEI|CPSNL|CMQ|CNO|OCP|RCDSO|BCCNM|CRNA|"
    r"LIC(?:ENCE|ENSE)?|REG(?:ISTRATION|\.)?|NO|NUM(?:BER)?|ID|"
    r"ON|QC|BC|AB|SK|MB|NS|NB|PE|NL|YT|NT|NU"
    r")\b[\s\-#:.]*",
    re.IGNORECASE,
)

_MINC_RE = re.compile(r"^([A-Z]{2})([A-Z]{2})(\d{7})(\d)$")


@dataclass(frozen=True, slots=True)
class Identifier:
    """A namespaced provider identifier."""

    system: str
    value: str
    """Normalised value: uppercase alphanumeric, noise prefixes removed."""
    identifier_type: IdentifierType = IdentifierType.OTHER
    raw: str = ""
    issuing_authority: str = ""
    jurisdiction: Jurisdiction | None = None
    profession: Profession | None = None
    status: IdentifierStatus = IdentifierStatus.UNKNOWN
    valid_from: date | None = None
    valid_to: date | None = None
    #: True when the value matches the issuing body's documented format. Advisory
    #: only -- published format documentation goes stale, so an implausible value
    #: is a warning, never a rejection.
    format_plausible: bool = True
    format_note: str = ""
    #: Identifier this one replaced, for reassignment chains.
    supersedes: str = ""
    extra: dict[str, str] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not self.value

    @property
    def key(self) -> tuple[str, str]:
        """The only sound equality key: namespace plus value."""
        return (self.system, self.value)

    @property
    def is_nationally_unique(self) -> bool:
        return self.identifier_type.is_nationally_unique

    @property
    def is_stable(self) -> bool:
        return self.identifier_type.is_stable_over_career

    def matches(self, other: Identifier) -> bool:
        """True when two identifiers are equal *within the same namespace*."""
        if self.is_empty or other.is_empty:
            return False
        return self.key == other.key

    def conflicts_with(self, other: Identifier) -> bool:
        """True when two identifiers share a namespace but hold different values.

        Only meaningful for identifiers whose namespace admits exactly one value
        per person. A provider legitimately holds several payee numbers under one
        practitioner number, and several ``(UIN, office)`` pairs, so those types
        are excluded.
        """
        if self.is_empty or other.is_empty:
            return False
        if self.system != other.system:
            return False
        if self.identifier_type in _MULTI_VALUED_TYPES:
            return False
        return self.value != other.value


#: Identifier types where one provider legitimately holds several values in the
#: same namespace, so a value difference is not a conflict.
_MULTI_VALUED_TYPES = frozenset(
    {
        IdentifierType.PROVINCIAL_PAYEE,
        IdentifierType.CDA_OFFICE,
        IdentifierType.HCAI_FACILITY,
        IdentifierType.HCAI_PROVIDER,
        IdentifierType.BENEFITS_NETWORK_ID,
        IdentifierType.SOURCE_RECORD_ID,
        IdentifierType.OTHER,
    }
)


def normalize_identifier_value(value: object, *, strip_noise: bool = True) -> str:
    """Reduce a raw identifier to uppercase alphanumerics.

    Deliberately does **not** zero-pad or truncate. A live sample of one
    provincial physician register returned both 5-digit and 6-digit numbers with
    no zero padding, so ``23257`` and ``023257`` must not be forced to a common
    width -- but neither should padding be invented.

    >>> normalize_identifier_value("ON-12345")
    '12345'
    >>> normalize_identifier_value("CPSO #101955")
    '101955'
    >>> normalize_identifier_value("CAMD-1234-5679")
    'CAMD12345679'
    """
    text = clean_str(value)
    if not text:
        return ""
    upper = fold_accents(text).upper()
    if strip_noise:
        # Repeatedly strip leading noise tokens, but never strip away everything.
        for _ in range(3):
            stripped = _NOISE_PREFIX_RE.sub("", upper, count=1)
            if stripped == upper or not re.search(r"[A-Z0-9]", stripped):
                break
            upper = stripped
    return re.sub(r"[^A-Z0-9]", "", upper)


def minc_check_digit(serial: str) -> int:
    """Compute the MINC check digit for a 7-digit serial using the Luhn algorithm.

    The published MINC specification states the twelfth character is "a check
    digit generated by mathematical formula as a check for transposition errors"
    without naming the algorithm. Luhn is the standard choice for that purpose and
    reproduces the published sample ``CAMD-1234-5679`` (serial ``1234567``,
    check digit ``9``). Treated as advisory only: a failing check digit lowers
    ``format_plausible`` and never rejects a record.
    """
    digits = [int(ch) for ch in serial]
    total = 0
    # Double every second digit from the right of the serial.
    for index, digit in enumerate(reversed(digits)):
        if index % 2 == 0:
            doubled = digit * 2
            total += doubled - 9 if doubled > 9 else doubled
        else:
            total += digit
    return (10 - (total % 10)) % 10


def validate_minc(value: str) -> tuple[bool, str]:
    """Validate a normalised MINC. Returns ``(plausible, note)``."""
    match = _MINC_RE.match(value)
    if not match:
        return False, "MINC must be 12 characters: 2-letter country, 2-letter profession, 7-digit serial, 1 check digit"
    country, profession, serial, check = match.groups()
    if country != "CA":
        return False, f"MINC country code {country!r} is not CA"
    if profession != "MD":
        return False, f"MINC profession code {profession!r} is not MD (physicians only)"
    expected = minc_check_digit(serial)
    if int(check) != expected:
        return False, "MINC check digit does not validate"
    return True, ""


def normalize_identifier(
    value: object,
    *,
    identifier_type: IdentifierType = IdentifierType.COLLEGE_LICENCE,
    system: str | None = None,
    college_code: str | None = None,
    jurisdiction: Jurisdiction | None = None,
    profession: Profession | None = None,
    status: IdentifierStatus = IdentifierStatus.UNKNOWN,
    valid_from: date | None = None,
    valid_to: date | None = None,
    supersedes: object = None,
    issuing_authority: str = "",
) -> Identifier:
    """Normalise a raw identifier and bind it to an explicit namespace.

    >>> ident = normalize_identifier("ON-12345", college_code="CPSO",
    ...                              jurisdiction=Jurisdiction.ON,
    ...                              profession=Profession.PHYSICIAN)
    >>> ident.value
    '12345'
    >>> ident.system
    'https://fhir.infoway-inforoute.ca/NamingSystem/ca-on-license-physician'
    """
    raw = clean_str(value)
    # MINC values contain meaningful letters, so do not strip a leading "CA".
    strip_noise = identifier_type is not IdentifierType.MINC
    normalised = normalize_identifier_value(raw, strip_noise=strip_noise)

    if identifier_type is IdentifierType.MINC:
        resolved_system = system or MINC_SYSTEM
        plausible, note = validate_minc(normalised) if normalised else (False, "empty")
    else:
        resolved_system = system or resolve_naming_system(
            college_code=college_code,
            profession=profession,
            jurisdiction=jurisdiction,
            identifier_type=identifier_type,
        )
        licence_format = licence_format_for(college_code, resolved_system)
        plausible = licence_format.plausible(normalised) if normalised else False
        note = "" if plausible else licence_format.notes

    return Identifier(
        system=resolved_system,
        value=normalised,
        identifier_type=identifier_type,
        raw=raw,
        issuing_authority=issuing_authority or (college_code or "").upper(),
        jurisdiction=jurisdiction,
        profession=profession,
        status=status,
        valid_from=valid_from,
        valid_to=valid_to,
        format_plausible=plausible,
        format_note=note or "",
        supersedes=normalize_identifier_value(supersedes) if supersedes else "",
    )


def best_shared_identifier(
    left: list[Identifier], right: list[Identifier]
) -> Identifier | None:
    """Return the strongest identifier the two records share.

    Preference order: nationally unique identifiers (MINC, CDA UIN) first, then
    jurisdiction-scoped college licences, then anything else. Used so the matcher
    can report *which* identifier justified a decision.
    """

    def rank(identifier: Identifier) -> tuple[int, int]:
        return (
            2 if identifier.is_nationally_unique else 1 if identifier.identifier_type
            is IdentifierType.COLLEGE_LICENCE else 0,
            1 if identifier.format_plausible else 0,
        )

    right_index: dict[tuple[str, str], Identifier] = {
        i.key: i for i in right if not i.is_empty
    }
    shared = [i for i in left if not i.is_empty and i.key in right_index]
    if not shared:
        return None
    return max(shared, key=rank)


def conflicting_identifiers(
    left: list[Identifier], right: list[Identifier]
) -> list[tuple[Identifier, Identifier]]:
    """Find identifier pairs that share a namespace but disagree on value.

    A disagreement inside a single-valued namespace is strong evidence of
    non-identity: two distinct Ontario physician registration numbers cannot
    belong to one physician. This is the basis of the cannot-link constraint.
    """
    conflicts: list[tuple[Identifier, Identifier]] = []
    by_system: dict[str, list[Identifier]] = {}
    for identifier in right:
        if not identifier.is_empty:
            by_system.setdefault(identifier.system, []).append(identifier)
    for identifier in left:
        if identifier.is_empty:
            continue
        for candidate in by_system.get(identifier.system, ()):
            if identifier.conflicts_with(candidate):
                conflicts.append((identifier, candidate))
    return conflicts


__all__ = [
    "Identifier",
    "best_shared_identifier",
    "conflicting_identifiers",
    "minc_check_digit",
    "normalize_identifier",
    "normalize_identifier_value",
    "validate_minc",
]
