"""Declarative field mapping from source columns to the canonical record.

A :class:`MappingProfile` describes *where* a registry extract keeps each
canonical attribute. Profiles are data, not code, so onboarding a new registry is
a YAML file rather than a code change -- which matters because there are dozens of
Canadian regulatory colleges plus a payer, benefits and auto-insurance rail per
province, each with its own column names.

Every field spec is a *list* of candidate column names tried in order, so one
profile can absorb minor schema drift between extracts of the same source.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from ..normalization.addresses import build_address
from ..normalization.dates import parse_date, parse_optional_date
from ..normalization.identifiers import Identifier, normalize_identifier
from ..normalization.names import resolve_name
from ..normalization.record import (
    LocationRecord,
    NameRecord,
    NormalizedRecord,
    SpecialtyRecord,
    compute_content_hash,
)
from ..normalization.text import clean_str, is_blank, normalize_key, squash_whitespace
from ..reference.enums import (
    IdentifierType,
    Jurisdiction,
    LocationRole,
    NameUse,
    Profession,
)
from ..reference.specialties import (
    canonical_certifying_body,
    canonical_specialty,
    split_specialty_field,
)
from ..reference.vocabularies import (
    canonical_identifier_type,
    canonical_jurisdiction,
    canonical_profession,
    canonical_registration_class,
    canonical_status,
)

PROFILE_DIR = Path(__file__).parent / "profiles"

#: Values that a boolean-ish source column uses for truth.
_TRUE_VALUES = frozenset({"true", "t", "yes", "y", "1", "oui", "x"})
_FALSE_VALUES = frozenset({"false", "f", "no", "n", "0", "non"})


class MappingError(ValueError):
    """Raised when a mapping profile is invalid."""


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, Iterable):
        return [str(item) for item in value]
    return [str(value)]


@dataclass(frozen=True, slots=True)
class IdentifierSpec:
    """Where one identifier type lives in the source schema."""

    identifier_type: IdentifierType
    fields: tuple[str, ...]
    system: str | None = None
    college_code: str | None = None
    jurisdiction: Jurisdiction | None = None
    profession: Profession | None = None
    supersedes_fields: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> IdentifierSpec:
        raw_type = data.get("type") or data.get("identifier_type")
        identifier_type = (
            canonical_identifier_type(str(raw_type)) if raw_type else IdentifierType.OTHER
        )
        jurisdiction_raw = data.get("jurisdiction")
        profession_raw = data.get("profession")
        return cls(
            identifier_type=identifier_type,
            fields=tuple(_as_list(data.get("fields"))),
            system=data.get("system"),
            college_code=data.get("college_code"),
            jurisdiction=canonical_jurisdiction(str(jurisdiction_raw)) if jurisdiction_raw else None,
            profession=canonical_profession(str(profession_raw)) if profession_raw else None,
            supersedes_fields=tuple(_as_list(data.get("supersedes_fields"))),
        )


@dataclass(frozen=True, slots=True)
class LocationSpec:
    """Where a practice location lives in the source schema."""

    role: LocationRole = LocationRole.PRIMARY
    lines: tuple[str, ...] = ()
    street: tuple[str, ...] = ()
    unit: tuple[str, ...] = ()
    city: tuple[str, ...] = ()
    province: tuple[str, ...] = ()
    postal: tuple[str, ...] = ()
    phone: tuple[str, ...] = ()
    fax: tuple[str, ...] = ()
    facility: tuple[str, ...] = ()
    organisation: tuple[str, ...] = ()
    one_line: tuple[str, ...] = ()
    not_in_practice: tuple[str, ...] = ()
    valid_from: tuple[str, ...] = ()
    valid_to: tuple[str, ...] = ()
    #: Column holding a list of nested location objects.
    list_field: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], default_role: LocationRole) -> LocationSpec:
        role_raw = data.get("role")
        role = LocationRole(role_raw) if role_raw else default_role
        return cls(
            role=role,
            lines=tuple(_as_list(data.get("lines"))),
            street=tuple(_as_list(data.get("street"))),
            unit=tuple(_as_list(data.get("unit"))),
            city=tuple(_as_list(data.get("city"))),
            province=tuple(_as_list(data.get("province"))),
            postal=tuple(_as_list(data.get("postal"))),
            phone=tuple(_as_list(data.get("phone"))),
            fax=tuple(_as_list(data.get("fax"))),
            facility=tuple(_as_list(data.get("facility"))),
            organisation=tuple(_as_list(data.get("organisation"))),
            one_line=tuple(_as_list(data.get("one_line"))),
            not_in_practice=tuple(_as_list(data.get("not_in_practice"))),
            valid_from=tuple(_as_list(data.get("valid_from"))),
            valid_to=tuple(_as_list(data.get("valid_to"))),
            list_field=tuple(_as_list(data.get("list_field"))),
        )


@dataclass(frozen=True, slots=True)
class MappingProfile:
    """A complete source-to-canonical field mapping."""

    name: str
    description: str = ""
    college_code: str | None = None
    jurisdiction: Jurisdiction | None = None
    default_profession: Profession = Profession.UNKNOWN
    publishes_date_of_birth: bool = False

    record_id_fields: tuple[str, ...] = ()
    given_fields: tuple[str, ...] = ()
    middle_fields: tuple[str, ...] = ()
    family_fields: tuple[str, ...] = ()
    display_name_fields: tuple[str, ...] = ()
    organisation_name_fields: tuple[str, ...] = ()
    former_name_fields: tuple[str, ...] = ()
    alias_name_fields: tuple[str, ...] = ()

    identifiers: tuple[IdentifierSpec, ...] = ()

    date_of_birth_fields: tuple[str, ...] = ()
    gender_fields: tuple[str, ...] = ()
    profession_fields: tuple[str, ...] = ()
    #: Ordered by increasing specificity: later fields win a disagreement.
    registration_status_fields: tuple[str, ...] = ()
    registration_class_fields: tuple[str, ...] = ()
    status_as_of_fields: tuple[str, ...] = ()
    first_registered_fields: tuple[str, ...] = ()
    specialty_fields: tuple[str, ...] = ()
    certifying_body_fields: tuple[str, ...] = ()
    language_fields: tuple[str, ...] = ()
    education_institution_fields: tuple[str, ...] = ()
    education_year_fields: tuple[str, ...] = ()
    hospital_fields: tuple[str, ...] = ()

    primary_location: LocationSpec = field(default_factory=LocationSpec)
    additional_locations: tuple[LocationSpec, ...] = ()

    restriction_fields: tuple[str, ...] = ()
    notification_fields: tuple[str, ...] = ()
    deceased_fields: tuple[str, ...] = ()
    retrieved_at_fields: tuple[str, ...] = ()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MappingProfile:
        if not data.get("name"):
            raise MappingError("Mapping profile requires a 'name'")

        name_block = data.get("name_fields") or data.get("names") or {}
        location_block = data.get("primary_location") or {}
        additional_block = data.get("additional_locations") or []
        if isinstance(additional_block, Mapping):
            additional_block = [additional_block]
        flags = data.get("flags") or {}
        jurisdiction_raw = data.get("jurisdiction")
        profession_raw = data.get("default_profession")

        return cls(
            name=str(data["name"]),
            description=str(data.get("description", "")),
            college_code=data.get("college_code"),
            jurisdiction=canonical_jurisdiction(str(jurisdiction_raw)) if jurisdiction_raw else None,
            default_profession=(
                canonical_profession(str(profession_raw)) if profession_raw else Profession.UNKNOWN
            ),
            publishes_date_of_birth=bool(data.get("publishes_date_of_birth", False)),
            record_id_fields=tuple(_as_list(data.get("record_id"))),
            given_fields=tuple(_as_list(name_block.get("given"))),
            middle_fields=tuple(_as_list(name_block.get("middle"))),
            family_fields=tuple(_as_list(name_block.get("family"))),
            display_name_fields=tuple(_as_list(name_block.get("display"))),
            organisation_name_fields=tuple(_as_list(name_block.get("organisation"))),
            former_name_fields=tuple(_as_list(name_block.get("former"))),
            alias_name_fields=tuple(_as_list(name_block.get("alias"))),
            identifiers=tuple(
                IdentifierSpec.from_dict(spec) for spec in data.get("identifiers", [])
            ),
            date_of_birth_fields=tuple(_as_list(data.get("date_of_birth"))),
            gender_fields=tuple(_as_list(data.get("gender"))),
            profession_fields=tuple(_as_list(data.get("profession"))),
            registration_status_fields=tuple(_as_list(data.get("registration_status"))),
            registration_class_fields=tuple(_as_list(data.get("registration_class"))),
            status_as_of_fields=tuple(_as_list(data.get("status_as_of"))),
            first_registered_fields=tuple(_as_list(data.get("first_registered_on"))),
            specialty_fields=tuple(_as_list(data.get("specialty"))),
            certifying_body_fields=tuple(_as_list(data.get("certifying_body"))),
            language_fields=tuple(_as_list(data.get("languages"))),
            education_institution_fields=tuple(_as_list(data.get("education_institution"))),
            education_year_fields=tuple(_as_list(data.get("education_year"))),
            hospital_fields=tuple(_as_list(data.get("hospital_affiliations"))),
            primary_location=LocationSpec.from_dict(location_block, LocationRole.PRIMARY),
            additional_locations=tuple(
                LocationSpec.from_dict(spec, LocationRole.SECONDARY) for spec in additional_block
            ),
            restriction_fields=tuple(_as_list(flags.get("restrictions"))),
            notification_fields=tuple(_as_list(flags.get("notifications"))),
            deceased_fields=tuple(_as_list(flags.get("deceased"))),
            retrieved_at_fields=tuple(_as_list(data.get("retrieved_at"))),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> MappingProfile:
        text = Path(path).read_text(encoding="utf-8")
        data = yaml.safe_load(text)
        if not isinstance(data, Mapping):
            raise MappingError(f"Profile {path} must contain a YAML mapping")
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Field extraction helpers
# ---------------------------------------------------------------------------


def _normalise_row_keys(row: Mapping[str, Any]) -> dict[str, Any]:
    """Index a raw row by a case- and separator-insensitive key.

    Source extracts disagree on casing and separators for the same logical
    column: ``postalcode``, ``postal_code``, ``Postal Code`` and ``PostalCode``
    all occur. Indexing on a folded key lets one profile entry match all of them.
    """
    indexed: dict[str, Any] = {}
    for key, value in row.items():
        if key is None:
            continue
        folded = normalize_key(str(key)).replace(" ", "")
        if folded and folded not in indexed:
            indexed[folded] = value
        indexed.setdefault(str(key), value)
    return indexed


def _pick(row: Mapping[str, Any], indexed: Mapping[str, Any], fields: Iterable[str]) -> Any:
    """Return the first populated value among ``fields``."""
    for name in fields:
        if name in row and not is_blank(row[name]):
            return row[name]
        folded = normalize_key(name).replace(" ", "")
        if folded in indexed and not is_blank(indexed[folded]):
            return indexed[folded]
    return None


def _pick_all(row: Mapping[str, Any], indexed: Mapping[str, Any], fields: Iterable[str]) -> list[Any]:
    """Return every populated value among ``fields``, preserving order."""
    values: list[Any] = []
    for name in fields:
        value = _pick(row, indexed, [name])
        if value is not None:
            values.append(value)
    return values


def _pick_bool(row: Mapping[str, Any], indexed: Mapping[str, Any], fields: Iterable[str]) -> bool:
    """Interpret a boolean-ish column.

    A populated free-text column (such as a practice-conditions narrative) counts
    as ``True``, because registers express "has restrictions" by publishing the
    restriction text rather than by setting a flag.
    """
    value = _pick(row, indexed, fields)
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    text = clean_str(value).casefold()
    if not text:
        return False
    if text in _TRUE_VALUES:
        return True
    if text in _FALSE_VALUES:
        return False
    return True


def _split_multi(value: Any) -> list[str]:
    """Split a multi-valued text column on the usual separators."""
    text = clean_str(value)
    if not text:
        return []
    for separator in ("|", ";", ","):
        if separator in text:
            return [part.strip() for part in text.split(separator) if part.strip()]
    return [text]


# ---------------------------------------------------------------------------
# The mapper
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MappedRecord:
    """Result of mapping one raw row."""

    record: NormalizedRecord | None
    errors: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.record is not None


class RecordMapper:
    """Applies a :class:`MappingProfile` to raw rows."""

    def __init__(self, profile: MappingProfile, source_code: str) -> None:
        self.profile = profile
        self.source_code = source_code

    # -- public API ----------------------------------------------------

    def map_row(self, row: Mapping[str, Any], row_index: int = 0) -> MappedRecord:
        """Map one raw row into a :class:`NormalizedRecord`.

        Never raises for data problems: a row that cannot be identified is
        returned as an error so the rest of the file still loads. A single
        malformed row must not abort an ingest of a hundred thousand providers.
        """
        profile = self.profile
        indexed = _normalise_row_keys(row)
        warnings: list[str] = []

        record_id = self._record_id(row, indexed)
        if not record_id:
            return MappedRecord(
                record=None,
                errors=(
                    "Cannot determine a source record identifier from fields "
                    f"{list(profile.record_id_fields) or '<unspecified>'}",
                ),
            )

        names = self._names(row, indexed, warnings)
        if not names:
            return MappedRecord(
                record=None, errors=("Record has no usable provider name",)
            )

        profession = self._profession(row, indexed)
        identifiers = self._identifiers(row, indexed, profession, warnings)
        dob = self._date_of_birth(row, indexed, warnings)
        specialties, specialty_present = self._specialties(row, indexed)
        locations = self._locations(row, indexed, warnings)
        organisation = clean_str(_pick(row, indexed, profile.organisation_name_fields))

        status = canonical_status(*[clean_str(v) for v in _pick_all(row, indexed, profile.registration_status_fields)])
        status_raw = " | ".join(
            clean_str(v) for v in _pick_all(row, indexed, profile.registration_status_fields)
        )
        class_raw = clean_str(_pick(row, indexed, profile.registration_class_fields))

        languages = tuple(
            squash_whitespace(part)
            for value in _pick_all(row, indexed, profile.language_fields)
            for part in _split_multi(value)
        )
        hospitals = tuple(
            squash_whitespace(part)
            for value in _pick_all(row, indexed, profile.hospital_fields)
            for part in _split_multi(value)
        )

        education_year_raw = _pick(row, indexed, profile.education_year_fields)
        education_year = None
        if education_year_raw is not None:
            parsed_year = parse_date(education_year_raw)
            education_year = parsed_year.year

        retrieved_at = self._retrieved_at(row, indexed)

        record = NormalizedRecord(
            source_code=self.source_code,
            source_record_id=record_id,
            content_hash=compute_content_hash(dict(row)),
            retrieved_at=retrieved_at,
            names=tuple(names),
            identifiers=tuple(identifiers),
            date_of_birth=dob,
            gender=clean_str(_pick(row, indexed, profile.gender_fields)),
            profession=profession,
            professions=(profession,) if profession is not Profession.UNKNOWN else (),
            registration_status=status,
            registration_status_raw=status_raw,
            registration_class=canonical_registration_class(class_raw),
            registration_class_raw=class_raw,
            status_as_of=parse_optional_date(_pick(row, indexed, profile.status_as_of_fields)),
            first_registered_on=parse_optional_date(
                _pick(row, indexed, profile.first_registered_fields)
            ),
            specialties=tuple(specialties),
            specialty_field_present=specialty_present,
            languages=languages,
            education_institution=clean_str(
                _pick(row, indexed, profile.education_institution_fields)
            ),
            education_year=education_year,
            locations=tuple(locations),
            organisation_name=organisation,
            organisation_key=normalize_key(organisation),
            hospital_affiliations=hospitals,
            has_practice_restrictions=_pick_bool(row, indexed, profile.restriction_fields),
            has_public_notifications=_pick_bool(row, indexed, profile.notification_fields),
            is_deceased=_pick_bool(row, indexed, profile.deceased_fields),
            warnings=tuple(warnings),
            raw=dict(row),
        )
        return MappedRecord(record=record)

    # -- field groups --------------------------------------------------

    def _record_id(self, row: Mapping[str, Any], indexed: Mapping[str, Any]) -> str:
        fields = self.profile.record_id_fields or ("id", "record_id", "provider_id")
        value = _pick(row, indexed, fields)
        return clean_str(value)

    def _names(
        self, row: Mapping[str, Any], indexed: Mapping[str, Any], warnings: list[str]
    ) -> list[NameRecord]:
        profile = self.profile
        given = _pick(row, indexed, profile.given_fields)
        family = _pick(row, indexed, profile.family_fields)
        middle = _pick(row, indexed, profile.middle_fields)
        display = _pick(row, indexed, profile.display_name_fields)
        organisation = _pick(row, indexed, profile.organisation_name_fields)

        primary = resolve_name(
            given=given,
            family=family,
            middle=middle,
            display=display,
            organisation_name=organisation,
        )
        if primary.is_empty:
            return []
        if primary.confidence < 0.5:
            warnings.append(
                f"Low-confidence name parse ({primary.parse_strategy}) for "
                f"{primary.display or '<unnamed>'}"
            )

        names = [
            NameRecord(
                parsed=primary,
                use=NameUse.OFFICIAL,
                raw=clean_str(display) or clean_str(family) or primary.display,
            )
        ]

        # Former names. One register publishes only the *most recent* former name
        # and omits changes the provider does not use professionally, so this is
        # useful but has known false negatives.
        for value in _pick_all(row, indexed, profile.former_name_fields):
            for part in _split_multi(value):
                parsed = resolve_name(display=part)
                if not parsed.is_empty and parsed.full_key != primary.full_key:
                    names.append(NameRecord(parsed=parsed, use=NameUse.FORMER, raw=part))

        for value in _pick_all(row, indexed, profile.alias_name_fields):
            for part in _split_multi(value):
                parsed = resolve_name(display=part)
                if not parsed.is_empty and parsed.full_key not in {n.parsed.full_key for n in names}:
                    names.append(NameRecord(parsed=parsed, use=NameUse.ALIAS, raw=part))

        return names

    def _profession(self, row: Mapping[str, Any], indexed: Mapping[str, Any]) -> Profession:
        value = _pick(row, indexed, self.profile.profession_fields)
        if value is not None:
            resolved = canonical_profession(clean_str(value))
            if resolved is not Profession.UNKNOWN:
                return resolved
        return self.profile.default_profession

    def _identifiers(
        self,
        row: Mapping[str, Any],
        indexed: Mapping[str, Any],
        profession: Profession,
        warnings: list[str],
    ) -> list[Identifier]:
        profile = self.profile
        identifiers: list[Identifier] = []
        seen: set[tuple[str, str]] = set()

        for spec in profile.identifiers:
            supersedes = _pick(row, indexed, spec.supersedes_fields)
            for raw_value in _pick_all(row, indexed, spec.fields):
                for part in _split_multi(raw_value):
                    identifier = normalize_identifier(
                        part,
                        identifier_type=spec.identifier_type,
                        system=spec.system,
                        college_code=spec.college_code or profile.college_code,
                        jurisdiction=spec.jurisdiction or profile.jurisdiction,
                        profession=spec.profession or profession,
                        supersedes=supersedes,
                    )
                    if identifier.is_empty or identifier.key in seen:
                        continue
                    seen.add(identifier.key)
                    identifiers.append(identifier)
                    if not identifier.format_plausible and identifier.format_note:
                        warnings.append(
                            f"Identifier {identifier.raw!r} does not match the documented "
                            f"format for {identifier.issuing_authority or identifier.system}"
                        )
        return identifiers

    def _date_of_birth(
        self, row: Mapping[str, Any], indexed: Mapping[str, Any], warnings: list[str]
    ):
        value = _pick(row, indexed, self.profile.date_of_birth_fields)
        if value is None:
            return None
        parsed = parse_date(value)
        if parsed.is_empty:
            warnings.append(f"Unparseable date of birth {clean_str(value)!r}")
            return None
        if not self.profile.publishes_date_of_birth:
            # Worth surfacing: no Canadian public provider register publishes date
            # of birth, so a DOB from a source configured as a public register
            # indicates either a mis-declared source or a data-provenance problem.
            warnings.append(
                "Date of birth present although this source is not configured as "
                "publishing date of birth; verify provenance and lawful basis"
            )
        if parsed.ambiguous_day_month:
            warnings.append(
                f"Ambiguous day/month in date of birth {clean_str(value)!r}; "
                "interpreted as day-first"
            )
        return parsed

    def _specialties(
        self, row: Mapping[str, Any], indexed: Mapping[str, Any]
    ) -> tuple[list[SpecialtyRecord], bool]:
        profile = self.profile
        present = any(
            name in row or normalize_key(name).replace(" ", "") in indexed
            for name in profile.specialty_fields
        )
        certifying_raw = clean_str(_pick(row, indexed, profile.certifying_body_fields))
        certifying = canonical_certifying_body(certifying_raw)

        records: list[SpecialtyRecord] = []
        seen: set[str] = set()
        for value in _pick_all(row, indexed, profile.specialty_fields):
            if isinstance(value, list):
                labels = [clean_str(item) for item in value]
            else:
                labels = split_specialty_field(clean_str(value))
            for position, label in enumerate(labels):
                if not label:
                    continue
                code = canonical_specialty(label)
                key = code or label.casefold()
                if key in seen:
                    continue
                seen.add(key)
                records.append(
                    SpecialtyRecord(
                        code=code,
                        raw=label,
                        certifying_body=certifying,
                        is_primary=position == 0 and not records,
                    )
                )
        return records, present

    def _locations(
        self, row: Mapping[str, Any], indexed: Mapping[str, Any], warnings: list[str]
    ) -> list[LocationRecord]:
        locations: list[LocationRecord] = []
        primary = self._build_location(row, indexed, self.profile.primary_location)
        if primary is not None:
            locations.append(primary)

        for spec in self.profile.additional_locations:
            if spec.list_field:
                locations.extend(self._nested_locations(row, indexed, spec, warnings))
            else:
                extra = self._build_location(row, indexed, spec)
                if extra is not None:
                    locations.append(extra)

        # Drop exact duplicates while preserving order and role precedence.
        deduplicated: list[LocationRecord] = []
        seen: set[tuple[str, str, str]] = set()
        for location in locations:
            key = (
                location.address.comparison_key,
                location.address.unit,
                location.role.value,
            )
            if key in seen:
                continue
            seen.add(key)
            deduplicated.append(location)
        return deduplicated

    def _build_location(
        self,
        row: Mapping[str, Any],
        indexed: Mapping[str, Any],
        spec: LocationSpec,
    ) -> LocationRecord | None:
        lines = [_pick(row, indexed, [name]) for name in spec.lines]
        lines = [line for line in lines if not is_blank(line)]
        address = build_address(
            lines=lines,
            street=_pick(row, indexed, spec.street),
            unit=_pick(row, indexed, spec.unit),
            city=_pick(row, indexed, spec.city),
            province=_pick(row, indexed, spec.province),
            postal=_pick(row, indexed, spec.postal),
            phone=_pick(row, indexed, spec.phone),
            fax=_pick(row, indexed, spec.fax),
            facility_name=_pick(row, indexed, spec.facility),
            role=spec.role,
            not_in_practice=_pick_bool(row, indexed, spec.not_in_practice),
            one_line=_pick(row, indexed, spec.one_line),
        )
        if address.is_empty and address.phone.is_empty:
            return None
        organisation = clean_str(_pick(row, indexed, spec.organisation))
        return LocationRecord(
            address=address,
            role=spec.role,
            valid_from=parse_optional_date(_pick(row, indexed, spec.valid_from)),
            valid_to=parse_optional_date(_pick(row, indexed, spec.valid_to)),
            organisation_name=organisation,
            organisation_key=normalize_key(organisation),
        )

    def _nested_locations(
        self,
        row: Mapping[str, Any],
        indexed: Mapping[str, Any],
        spec: LocationSpec,
        warnings: list[str],
    ) -> list[LocationRecord]:
        """Map a column holding a list of nested location objects.

        Nested sites are *not* back-filled from the primary location's city,
        province or postal code. The proof of concept did back-fill, which
        fabricated a plausible-looking address for a satellite site and then used
        it as match evidence -- a satellite clinic is frequently in a different
        municipality from the main office.
        """
        raw = _pick(row, indexed, spec.list_field)
        if raw is None:
            return []
        items: list[Any]
        if isinstance(raw, list):
            items = raw
        elif isinstance(raw, str):
            import json

            try:
                decoded = json.loads(raw)
            except (ValueError, TypeError):
                warnings.append(
                    f"Could not parse nested locations from {spec.list_field}; expected JSON"
                )
                return []
            items = decoded if isinstance(decoded, list) else [decoded]
        elif isinstance(raw, Mapping):
            items = [raw]
        else:
            return []

        results: list[LocationRecord] = []
        for item in items:
            if not isinstance(item, Mapping):
                continue
            nested_indexed = _normalise_row_keys(item)
            location = self._build_location(item, nested_indexed, spec)
            if location is not None:
                results.append(location)
        return results

    def _retrieved_at(self, row: Mapping[str, Any], indexed: Mapping[str, Any]) -> datetime | None:
        value = _pick(row, indexed, self.profile.retrieved_at_fields)
        if value is None:
            return None
        if isinstance(value, datetime):
            return value if value.tzinfo else value.replace(tzinfo=UTC)
        text = clean_str(value)
        for candidate in (text, text.replace("Z", "+00:00")):
            try:
                parsed = datetime.fromisoformat(candidate)
            except ValueError:
                continue
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
        as_date = parse_optional_date(text)
        if as_date is not None:
            return datetime(as_date.year, as_date.month, as_date.day, tzinfo=UTC)
        return None


# ---------------------------------------------------------------------------
# Profile registry
# ---------------------------------------------------------------------------


def load_builtin_profiles(directory: Path | None = None) -> dict[str, MappingProfile]:
    """Load every YAML profile shipped with the package."""
    target = directory or PROFILE_DIR
    profiles: dict[str, MappingProfile] = {}
    if not target.exists():
        return profiles
    for path in sorted(target.glob("*.yaml")):
        profile = MappingProfile.from_yaml(path)
        profiles[profile.name] = profile
    return profiles


_PROFILE_CACHE: dict[str, MappingProfile] | None = None


def get_profile(name: str) -> MappingProfile:
    """Look up a mapping profile by name."""
    global _PROFILE_CACHE
    if _PROFILE_CACHE is None:
        _PROFILE_CACHE = load_builtin_profiles()
    if name not in _PROFILE_CACHE:
        available = ", ".join(sorted(_PROFILE_CACHE)) or "<none>"
        raise MappingError(f"Unknown mapping profile {name!r}; available: {available}")
    return _PROFILE_CACHE[name]


def available_profiles() -> list[str]:
    global _PROFILE_CACHE
    if _PROFILE_CACHE is None:
        _PROFILE_CACHE = load_builtin_profiles()
    return sorted(_PROFILE_CACHE)


def register_profile(profile: MappingProfile) -> None:
    """Register a profile at runtime (used by tests and custom deployments)."""
    global _PROFILE_CACHE
    if _PROFILE_CACHE is None:
        _PROFILE_CACHE = load_builtin_profiles()
    _PROFILE_CACHE[profile.name] = profile


def reset_profile_cache() -> None:
    global _PROFILE_CACHE
    _PROFILE_CACHE = None


__all__ = [
    "PROFILE_DIR",
    "IdentifierSpec",
    "LocationSpec",
    "MappedRecord",
    "MappingError",
    "MappingProfile",
    "RecordMapper",
    "available_profiles",
    "get_profile",
    "load_builtin_profiles",
    "register_profile",
    "reset_profile_cache",
]
