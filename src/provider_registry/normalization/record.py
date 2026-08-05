"""The canonical normalised provider record.

:class:`NormalizedRecord` is the single in-memory representation that ingestion
produces and that matching, mastering and search consume. It is deliberately an
immutable value object holding *parsed* structures rather than loose strings, so
that no downstream component has to re-parse or re-guess.

Modelling decisions worth stating explicitly:

* **Names are a list, not a scalar.** Registers publish former names, and one
  register publishes only the *most recent* former name while omitting name
  changes that the provider does not use professionally. A married-name change
  where the provider keeps their maiden name for practice is therefore invisible
  in the college register but may well be present in a payer feed. Cross-source
  surname disagreement is expected and is not evidence of two different people.
* **Locations are a list with tenure dates.** One register uses a single row with
  an ``additionaladdresscount`` field rather than duplicating the provider per
  address, and tenure dates are what allow a locum to be distinguished from the
  host clinician who shares their address.
* **Identifiers are namespaced.** See :mod:`provider_registry.normalization.identifiers`.
* **Empty specialty is meaningful.** ``specialties == []`` with
  ``specialty_field_present == True`` means the provider is a general
  practitioner, not that the datum is missing.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, datetime

from ..reference.enums import (
    IdentifierType,
    Jurisdiction,
    LocationRole,
    NameUse,
    Profession,
    RegistrationClass,
    RegistrationStatus,
)
from ..reference.specialties import CertifyingBody
from .addresses import Address
from .dates import PartialDate
from .identifiers import Identifier
from .names import ParsedName
from .phone import PhoneNumber


@dataclass(frozen=True, slots=True)
class NameRecord:
    """One name a provider is known by."""

    parsed: ParsedName
    use: NameUse = NameUse.OFFICIAL
    valid_from: date | None = None
    valid_to: date | None = None
    raw: str = ""


@dataclass(frozen=True, slots=True)
class SpecialtyRecord:
    """A specialty designation as a ``(code, certifying body, effective date)`` triple.

    Specialty is not a scalar. In one province three certifying bodies appear --
    the national specialist college, the national family-medicine college, and the
    provincial college itself for recognised specialists -- and the register
    publishes the certifying body and effective date per specialty row.
    """

    code: str | None
    raw: str = ""
    certifying_body: CertifyingBody = CertifyingBody.UNKNOWN
    effective_date: date | None = None
    is_primary: bool = False


@dataclass(frozen=True, slots=True)
class LocationRecord:
    """A practice location plus its tenure."""

    address: Address
    role: LocationRole = LocationRole.PRIMARY
    valid_from: date | None = None
    valid_to: date | None = None
    #: Free-text organisation/clinic name distinct from the address facility line.
    organisation_name: str = ""
    organisation_key: str = ""

    @property
    def is_current(self) -> bool:
        return self.valid_to is None or self.valid_to >= date.today()


@dataclass(frozen=True, slots=True)
class NormalizedRecord:
    """A single source record after normalisation.

    One instance corresponds to one row in one upstream registry extract. Several
    of these are later clustered into a master provider identity.
    """

    # --- Provenance -------------------------------------------------------
    source_code: str
    source_record_id: str
    #: Stable hash of the raw payload, used for idempotent re-ingestion.
    content_hash: str = ""
    retrieved_at: datetime | None = None

    # --- Identity ---------------------------------------------------------
    names: tuple[NameRecord, ...] = field(default=())
    identifiers: tuple[Identifier, ...] = field(default=())
    date_of_birth: PartialDate | None = None
    gender: str = ""

    # --- Professional -----------------------------------------------------
    profession: Profession = Profession.UNKNOWN
    professions: tuple[Profession, ...] = field(default=())
    registration_status: RegistrationStatus = RegistrationStatus.UNKNOWN
    registration_status_raw: str = ""
    registration_class: RegistrationClass = RegistrationClass.UNKNOWN
    registration_class_raw: str = ""
    status_as_of: date | None = None
    first_registered_on: date | None = None
    specialties: tuple[SpecialtyRecord, ...] = field(default=())
    #: Distinguishes "no specialty designation" (general practitioner) from
    #: "the source did not supply a specialty field at all".
    specialty_field_present: bool = False
    languages: tuple[str, ...] = field(default=())
    education_institution: str = ""
    education_year: int | None = None

    # --- Practice ---------------------------------------------------------
    locations: tuple[LocationRecord, ...] = field(default=())
    organisation_name: str = ""
    organisation_key: str = ""
    hospital_affiliations: tuple[str, ...] = field(default=())

    # --- Regulatory flags -------------------------------------------------
    has_practice_restrictions: bool = False
    has_public_notifications: bool = False
    is_deceased: bool = False

    # --- Quality ----------------------------------------------------------
    #: Non-fatal normalisation observations, surfaced through the ingest API.
    warnings: tuple[str, ...] = field(default=())
    raw: dict = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Derived accessors
    # ------------------------------------------------------------------

    @property
    def primary_name(self) -> ParsedName:
        for name in self.names:
            if name.use is NameUse.OFFICIAL:
                return name.parsed
        return self.names[0].parsed if self.names else ParsedName()

    @property
    def all_name_keys(self) -> frozenset[str]:
        """Every full-name comparison key, including former and alias names."""
        return frozenset(n.parsed.full_key for n in self.names if n.parsed.full_key)

    @property
    def family_keys(self) -> frozenset[str]:
        return frozenset(n.parsed.family_key for n in self.names if n.parsed.family_key)

    @property
    def phonetic_keys(self) -> frozenset[str]:
        keys: set[str] = set()
        for name in self.names:
            for value in (
                name.parsed.family_soundex,
                name.parsed.family_metaphone,
                name.parsed.family_nysiis,
            ):
                if value:
                    keys.add(value)
        return frozenset(keys)

    @property
    def primary_location(self) -> LocationRecord | None:
        for location in self.locations:
            if location.role is LocationRole.PRIMARY:
                return location
        return self.locations[0] if self.locations else None

    @property
    def specialty_codes(self) -> frozenset[str]:
        return frozenset(s.code for s in self.specialties if s.code)

    @property
    def is_general_practitioner(self) -> bool:
        """True when the source published a specialty field that was empty."""
        return self.specialty_field_present and not self.specialties

    @property
    def identifier_keys(self) -> frozenset[tuple[str, str]]:
        return frozenset(i.key for i in self.identifiers if not i.is_empty)

    @property
    def fsa_keys(self) -> frozenset[str]:
        return frozenset(
            loc.address.postal.fsa for loc in self.locations if loc.address.postal.fsa
        )

    @property
    def phone_keys(self) -> frozenset[str]:
        keys: set[str] = set()
        for location in self.locations:
            for phone in (location.address.phone, location.address.fax):
                if phone.valid and not phone.is_fictitious:
                    keys.add(phone.comparison_key)
        return frozenset(keys)

    def identifiers_of_type(self, identifier_type: IdentifierType) -> tuple[Identifier, ...]:
        return tuple(i for i in self.identifiers if i.identifier_type is identifier_type)

    def licence_jurisdictions(self) -> frozenset[Jurisdiction]:
        return frozenset(
            i.jurisdiction
            for i in self.identifiers
            if i.identifier_type is IdentifierType.COLLEGE_LICENCE and i.jurisdiction is not None
        )

    def current_locations(self) -> tuple[LocationRecord, ...]:
        return tuple(loc for loc in self.locations if loc.is_current)

    def phones(self) -> tuple[PhoneNumber, ...]:
        return tuple(
            loc.address.phone for loc in self.locations if not loc.address.phone.is_empty
        )

    def with_warnings(self, *messages: str) -> NormalizedRecord:
        """Return a copy with additional warnings appended."""
        if not messages:
            return self
        existing = list(self.warnings)
        for message in messages:
            if message and message not in existing:
                existing.append(message)
        return _replace(self, warnings=tuple(existing))


def _replace(record: NormalizedRecord, **changes) -> NormalizedRecord:
    """``dataclasses.replace`` equivalent that works with ``slots=True``."""
    values = {
        name: getattr(record, name)
        for name in NormalizedRecord.__dataclass_fields__  # noqa: SLF001
    }
    values.update(changes)
    return NormalizedRecord(**values)


def compute_content_hash(payload: object) -> str:
    """Stable SHA-256 of a raw source payload for idempotent re-ingestion.

    Keys are sorted so that two logically identical payloads serialised in
    different orders hash identically, which is what allows a re-run of the same
    extract to be a no-op rather than producing duplicate source records.
    """
    serialised = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(serialised.encode("utf-8")).hexdigest()


__all__ = [
    "LocationRecord",
    "NameRecord",
    "NormalizedRecord",
    "SpecialtyRecord",
    "compute_content_hash",
]
