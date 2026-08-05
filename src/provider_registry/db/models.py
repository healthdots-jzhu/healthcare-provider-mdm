"""Unified provider registry schema.

Entity map
----------
::

    RegistrySource ──< IngestJob ──< SourceRecord ──┬─< SourceName
                                                    ├─< SourceIdentifier
                                                    ├─< SourceLocation
                                                    └─< SourceSpecialty
                                                          │
                                    CandidatePair >───────┤
                                                          │
    Provider (master) ──< ProviderSourceLink >────────────┘
       ├─< ProviderIdentifier
       ├─< ProviderName
       ├─< ProviderLocation
       └─< ProviderSpecialty

    MatchConstraint   (steward must-link / cannot-link assertions)
    ReviewTask        (human adjudication queue)
    AuditEvent        (append-only provenance trail)

Key design choices
------------------
**Source records are never overwritten in place.** Each ingest of the same
upstream record creates a new row and supersedes the previous one, because a
public register is not append-only at the source -- colleges explicitly reserve
the right to stop publishing information they consider obsolete, so facts
disappear as well as change. Retaining superseded versions is also what makes an
individual-access request under PIPEDA answerable.

**The master provider is a cluster, not a row that replaces its inputs.** Every
mastered attribute records which source record it survived from, so any merge can
be explained and reversed. A false merge in this domain misroutes claims and
attaches one clinician's discipline history to another.
"""

from __future__ import annotations

from datetime import date, datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ..reference.enums import (
    AddressValidationStatus,
    ConfidenceLevel,
    ConstraintType,
    DecisionBasis,
    IdentifierStatus,
    IdentifierType,
    IngestStatus,
    Jurisdiction,
    LocationRole,
    MatchDecision,
    NameUse,
    Profession,
    RegistrationClass,
    RegistrationStatus,
    ResolutionStatus,
    ReviewOutcome,
    SourceKind,
)
from .base import Base, TimestampMixin, UTCDateTime, UUIDPrimaryKeyMixin, utcnow

# Enum columns are stored as their string values rather than as native database
# enums. Registration status and class are open vocabularies (see
# reference.enums) and a native enum would require a migration every time a
# college publishes a value nobody has seen before.
_ENUM_LEN = 48


# ---------------------------------------------------------------------------
# Sources and ingestion
# ---------------------------------------------------------------------------


class RegistrySource(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """An upstream provider registry that supplies extracts."""

    __tablename__ = "registry_source"

    code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    kind: Mapped[SourceKind] = mapped_column(String(_ENUM_LEN), nullable=False)
    jurisdiction: Mapped[Jurisdiction | None] = mapped_column(String(8))
    #: College short code when this source is a regulatory register.
    college_code: Mapped[str | None] = mapped_column(String(32))
    #: Default profession for records from this source, used when the extract
    #: itself does not carry a profession column.
    default_profession: Mapped[Profession | None] = mapped_column(String(_ENUM_LEN))
    #: Survivorship weight in [0, 1]. Defaults from the source kind.
    trust_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.5)
    #: Whether this source publishes date of birth at all. No Canadian public
    #: provider register does; a source that claims to is a payer or HR feed.
    publishes_date_of_birth: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    publishes_former_names: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    #: Name of the ingestion mapping profile applied by default.
    default_mapping_profile: Mapped[str | None] = mapped_column(String(128))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    notes: Mapped[str | None] = mapped_column(Text)
    source_metadata: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

    ingest_jobs: Mapped[list[IngestJob]] = relationship(
        back_populates="source", cascade="all, delete-orphan", passive_deletes=True
    )
    records: Mapped[list[SourceRecord]] = relationship(
        back_populates="source", cascade="all, delete-orphan", passive_deletes=True
    )

    __table_args__ = (
        CheckConstraint("trust_score >= 0.0 AND trust_score <= 1.0", name="trust_score_range"),
    )


class IngestJob(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """One load of one file into the registry."""

    __tablename__ = "ingest_job"

    source_id: Mapped[str] = mapped_column(
        ForeignKey("registry_source.id", ondelete="CASCADE"), nullable=False, index=True
    )
    status: Mapped[IngestStatus] = mapped_column(
        String(_ENUM_LEN), nullable=False, default=IngestStatus.PENDING, index=True
    )
    filename: Mapped[str | None] = mapped_column(String(512))
    file_format: Mapped[str | None] = mapped_column(String(32))
    mapping_profile: Mapped[str | None] = mapped_column(String(128))
    #: SHA-256 of the uploaded payload. A repeated upload of a byte-identical
    #: file is detected here rather than by re-parsing every row.
    file_hash: Mapped[str | None] = mapped_column(String(64), index=True)
    file_bytes: Mapped[int | None] = mapped_column(Integer)

    records_read: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    records_created: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    records_updated: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    records_unchanged: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    records_failed: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    error_message: Mapped[str | None] = mapped_column(Text)
    #: Row-level errors and normalisation warnings, truncated to a bounded count.
    issues: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    requested_by: Mapped[str | None] = mapped_column(String(255))

    source: Mapped[RegistrySource] = relationship(back_populates="ingest_jobs")
    records: Mapped[list[SourceRecord]] = relationship(back_populates="ingest_job")

    @property
    def duration_seconds(self) -> float | None:
        if self.started_at and self.finished_at:
            return (self.finished_at - self.started_at).total_seconds()
        return None


# ---------------------------------------------------------------------------
# Source-side (as-received) provider records
# ---------------------------------------------------------------------------


class SourceRecord(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """One provider record as received from one registry, after normalisation.

    Versioned: ``is_current`` marks the live version and ``superseded_by_id``
    chains to its replacement.
    """

    __tablename__ = "source_record"

    source_id: Mapped[str] = mapped_column(
        ForeignKey("registry_source.id", ondelete="CASCADE"), nullable=False, index=True
    )
    ingest_job_id: Mapped[str | None] = mapped_column(
        ForeignKey("ingest_job.id", ondelete="SET NULL"), index=True
    )
    #: The upstream primary key, e.g. a CPSO number or an HCAI provider row id.
    source_record_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    is_current: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, index=True)
    superseded_by_id: Mapped[str | None] = mapped_column(
        ForeignKey("source_record.id", ondelete="SET NULL")
    )
    version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    retrieved_at: Mapped[datetime | None] = mapped_column(UTCDateTime)

    # Denormalised identity attributes for search and blocking.
    given_name: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    middle_name: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    family_name: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    display_name: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    full_name_key: Mapped[str] = mapped_column(String(512), default="", nullable=False, index=True)
    family_name_key: Mapped[str] = mapped_column(String(255), default="", nullable=False, index=True)
    family_soundex: Mapped[str] = mapped_column(String(16), default="", nullable=False, index=True)
    family_metaphone: Mapped[str] = mapped_column(String(32), default="", nullable=False, index=True)
    family_nysiis: Mapped[str] = mapped_column(String(32), default="", nullable=False)
    name_parse_confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    #: Stored as an ISO string ("1975", "1975-03", "1975-03-12") because a
    #: DATE column cannot express year-only or year-month precision, and the one
    #: national holding that carries a birth attribute holds only year of birth.
    date_of_birth_iso: Mapped[str | None] = mapped_column(String(10))
    date_of_birth_precision: Mapped[str | None] = mapped_column(String(8))
    gender: Mapped[str] = mapped_column(String(32), default="", nullable=False)

    profession: Mapped[Profession] = mapped_column(
        String(_ENUM_LEN), default=Profession.UNKNOWN, nullable=False, index=True
    )
    registration_status: Mapped[RegistrationStatus] = mapped_column(
        String(_ENUM_LEN), default=RegistrationStatus.UNKNOWN, nullable=False, index=True
    )
    registration_status_raw: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    registration_class: Mapped[RegistrationClass] = mapped_column(
        String(_ENUM_LEN), default=RegistrationClass.UNKNOWN, nullable=False
    )
    registration_class_raw: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    status_as_of: Mapped[date | None] = mapped_column(Date)
    first_registered_on: Mapped[date | None] = mapped_column(Date)
    specialty_field_present: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    languages: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    education_institution: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    education_year: Mapped[int | None] = mapped_column(Integer)

    organisation_name: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    organisation_key: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    hospital_affiliations: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    has_practice_restrictions: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    has_public_notifications: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_deceased: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    warnings: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    #: The raw payload exactly as received, for audit and re-normalisation.
    raw_payload: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

    source: Mapped[RegistrySource] = relationship(back_populates="records")
    ingest_job: Mapped[IngestJob | None] = relationship(back_populates="records")
    names: Mapped[list[SourceName]] = relationship(
        back_populates="record", cascade="all, delete-orphan", passive_deletes=True
    )
    identifiers: Mapped[list[SourceIdentifier]] = relationship(
        back_populates="record", cascade="all, delete-orphan", passive_deletes=True
    )
    locations: Mapped[list[SourceLocation]] = relationship(
        back_populates="record", cascade="all, delete-orphan", passive_deletes=True
    )
    specialties: Mapped[list[SourceSpecialty]] = relationship(
        back_populates="record", cascade="all, delete-orphan", passive_deletes=True
    )
    provider_link: Mapped[ProviderSourceLink | None] = relationship(
        back_populates="record", cascade="all, delete-orphan", uselist=False, passive_deletes=True
    )

    __table_args__ = (
        # One current version per (source, upstream id). Enforced partially: the
        # unique index covers the version so history is retained.
        UniqueConstraint(
            "source_id", "source_record_id", "version", name="source_record_version"
        ),
        Index("ix_source_record_current", "source_id", "source_record_id", "is_current"),
        Index("ix_source_record_names", "family_name_key", "given_name"),
    )


class SourceName(Base, UUIDPrimaryKeyMixin):
    """A name a source record carries, including former and alias names."""

    __tablename__ = "source_name"

    record_id: Mapped[str] = mapped_column(
        ForeignKey("source_record.id", ondelete="CASCADE"), nullable=False, index=True
    )
    use: Mapped[NameUse] = mapped_column(String(_ENUM_LEN), default=NameUse.OFFICIAL, nullable=False)
    given_name: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    middle_name: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    family_name: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    full_name_key: Mapped[str] = mapped_column(String(512), default="", nullable=False, index=True)
    family_name_key: Mapped[str] = mapped_column(String(255), default="", nullable=False, index=True)
    family_compact: Mapped[str] = mapped_column(String(255), default="", nullable=False, index=True)
    given_canonical: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    family_soundex: Mapped[str] = mapped_column(String(16), default="", nullable=False, index=True)
    family_metaphone: Mapped[str] = mapped_column(String(32), default="", nullable=False, index=True)
    family_nysiis: Mapped[str] = mapped_column(String(32), default="", nullable=False)
    parse_confidence: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    parse_strategy: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    valid_from: Mapped[date | None] = mapped_column(Date)
    valid_to: Mapped[date | None] = mapped_column(Date)
    raw: Mapped[str] = mapped_column(String(512), default="", nullable=False)

    record: Mapped[SourceRecord] = relationship(back_populates="names")


class SourceIdentifier(Base, UUIDPrimaryKeyMixin):
    """A namespaced identifier carried by a source record.

    ``(system, value)`` is the only sound equality key: a registration number is
    unique only within its own ``(jurisdiction, profession, college)`` namespace.
    """

    __tablename__ = "source_identifier"

    record_id: Mapped[str] = mapped_column(
        ForeignKey("source_record.id", ondelete="CASCADE"), nullable=False, index=True
    )
    system: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    value: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    identifier_type: Mapped[IdentifierType] = mapped_column(
        String(_ENUM_LEN), nullable=False, index=True
    )
    raw_value: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    issuing_authority: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    jurisdiction: Mapped[Jurisdiction | None] = mapped_column(String(8))
    profession: Mapped[Profession | None] = mapped_column(String(_ENUM_LEN))
    status: Mapped[IdentifierStatus] = mapped_column(
        String(_ENUM_LEN), default=IdentifierStatus.UNKNOWN, nullable=False
    )
    valid_from: Mapped[date | None] = mapped_column(Date)
    valid_to: Mapped[date | None] = mapped_column(Date)
    format_plausible: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    format_note: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    #: Identifier this one replaced. Populated for reassignment chains such as
    #: the BC allied-health renumbering and CDA UIN specialty changes.
    supersedes_value: Mapped[str] = mapped_column(String(128), default="", nullable=False)

    record: Mapped[SourceRecord] = relationship(back_populates="identifiers")

    __table_args__ = (
        Index("ix_source_identifier_key", "system", "value"),
        UniqueConstraint("record_id", "system", "value", name="source_identifier_unique"),
    )


class SourceLocation(Base, UUIDPrimaryKeyMixin):
    """A practice location carried by a source record."""

    __tablename__ = "source_location"

    record_id: Mapped[str] = mapped_column(
        ForeignKey("source_record.id", ondelete="CASCADE"), nullable=False, index=True
    )
    role: Mapped[LocationRole] = mapped_column(
        String(_ENUM_LEN), default=LocationRole.PRIMARY, nullable=False
    )
    #: Institution name hoisted out of the street lines.
    facility_name: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    facility_key: Mapped[str] = mapped_column(String(512), default="", nullable=False, index=True)
    street: Mapped[str] = mapped_column(String(512), default="", nullable=False, index=True)
    unit: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    unit_type: Mapped[str] = mapped_column(String(16), default="", nullable=False)
    po_box: Mapped[str] = mapped_column(String(32), default="", nullable=False)
    city: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    city_key: Mapped[str] = mapped_column(String(255), default="", nullable=False, index=True)
    jurisdiction: Mapped[Jurisdiction | None] = mapped_column(String(8), index=True)
    jurisdiction_raw: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    postal_code: Mapped[str] = mapped_column(String(6), default="", nullable=False, index=True)
    postal_formatted: Mapped[str] = mapped_column(String(8), default="", nullable=False)
    postal_fsa: Mapped[str] = mapped_column(String(3), default="", nullable=False, index=True)
    postal_valid: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_rural: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    phone: Mapped[str] = mapped_column(String(16), default="", nullable=False, index=True)
    phone_extension: Mapped[str] = mapped_column(String(16), default="", nullable=False)
    fax: Mapped[str] = mapped_column(String(16), default="", nullable=False)
    organisation_name: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    organisation_key: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    #: True when the source flags this address as not a practice location.
    not_in_practice: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    valid_from: Mapped[date | None] = mapped_column(Date)
    valid_to: Mapped[date | None] = mapped_column(Date)

    validation_status: Mapped[AddressValidationStatus] = mapped_column(
        String(_ENUM_LEN), default=AddressValidationStatus.NOT_ATTEMPTED, nullable=False
    )
    validation_provider: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    validated_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    validation_detail: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

    raw_lines: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    record: Mapped[SourceRecord] = relationship(back_populates="locations")

    __table_args__ = (Index("ix_source_location_geo", "postal_fsa", "city_key"),)


class SourceSpecialty(Base, UUIDPrimaryKeyMixin):
    """A specialty designation as a ``(code, certifying body, effective date)`` triple."""

    __tablename__ = "source_specialty"

    record_id: Mapped[str] = mapped_column(
        ForeignKey("source_record.id", ondelete="CASCADE"), nullable=False, index=True
    )
    code: Mapped[str | None] = mapped_column(String(128), index=True)
    raw_value: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    certifying_body: Mapped[str] = mapped_column(String(_ENUM_LEN), default="unknown", nullable=False)
    effective_date: Mapped[date | None] = mapped_column(Date)
    is_primary: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    record: Mapped[SourceRecord] = relationship(back_populates="specialties")


# ---------------------------------------------------------------------------
# Master (golden) provider identities
# ---------------------------------------------------------------------------


class Provider(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """A mastered provider identity: the survivorship result over a cluster."""

    __tablename__ = "provider"

    #: Human-quotable stable public identifier, e.g. ``PRV-000123``.
    public_id: Mapped[str] = mapped_column(String(32), unique=True, nullable=False, index=True)

    given_name: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    middle_name: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    family_name: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    display_name: Mapped[str] = mapped_column(String(512), default="", nullable=False, index=True)
    full_name_key: Mapped[str] = mapped_column(String(512), default="", nullable=False, index=True)
    family_soundex: Mapped[str] = mapped_column(String(16), default="", nullable=False, index=True)

    date_of_birth_iso: Mapped[str | None] = mapped_column(String(10))
    gender: Mapped[str] = mapped_column(String(32), default="", nullable=False)

    primary_profession: Mapped[Profession] = mapped_column(
        String(_ENUM_LEN), default=Profession.UNKNOWN, nullable=False, index=True
    )
    professions: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    registration_status: Mapped[RegistrationStatus] = mapped_column(
        String(_ENUM_LEN), default=RegistrationStatus.UNKNOWN, nullable=False, index=True
    )
    registration_class: Mapped[RegistrationClass] = mapped_column(
        String(_ENUM_LEN), default=RegistrationClass.UNKNOWN, nullable=False
    )
    status_as_of: Mapped[date | None] = mapped_column(Date)
    #: Jurisdictions in which a licence identifier was observed. Multi-province
    #: licensure is real and one register publishes it only "where known".
    licensed_jurisdictions: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    languages: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    education_institution: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    education_year: Mapped[int | None] = mapped_column(Integer)

    has_practice_restrictions: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    has_public_notifications: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_deceased: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    #: Cluster quality.
    confidence_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    confidence_level: Mapped[ConfidenceLevel] = mapped_column(
        String(_ENUM_LEN), default=ConfidenceLevel.LOW, nullable=False, index=True
    )
    source_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    supporting_edges: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    possible_edges: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    #: Unresolved attribute disagreements within the cluster, e.g. two different
    #: surnames or two different specialty sets.
    conflicts: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    #: Which source record each mastered attribute survived from.
    attribute_provenance: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False, index=True)
    #: Set when this identity was split or merged away, pointing at the survivor.
    merged_into_id: Mapped[str | None] = mapped_column(
        ForeignKey("provider.id", ondelete="SET NULL")
    )
    last_resolved_at: Mapped[datetime | None] = mapped_column(UTCDateTime)

    source_links: Mapped[list[ProviderSourceLink]] = relationship(
        back_populates="provider", cascade="all, delete-orphan", passive_deletes=True
    )
    identifiers: Mapped[list[ProviderIdentifier]] = relationship(
        back_populates="provider", cascade="all, delete-orphan", passive_deletes=True
    )
    names: Mapped[list[ProviderName]] = relationship(
        back_populates="provider", cascade="all, delete-orphan", passive_deletes=True
    )
    locations: Mapped[list[ProviderLocation]] = relationship(
        back_populates="provider", cascade="all, delete-orphan", passive_deletes=True
    )
    specialties: Mapped[list[ProviderSpecialty]] = relationship(
        back_populates="provider", cascade="all, delete-orphan", passive_deletes=True
    )

    __table_args__ = (
        CheckConstraint(
            "confidence_score >= 0.0 AND confidence_score <= 1.0", name="confidence_range"
        ),
    )


class ProviderSourceLink(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """Membership of a source record in a mastered provider cluster."""

    __tablename__ = "provider_source_link"

    provider_id: Mapped[str] = mapped_column(
        ForeignKey("provider.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_record_id: Mapped[str] = mapped_column(
        ForeignKey("source_record.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        unique=True,
    )
    #: True for the record the mastered attributes primarily survived from.
    is_primary_source: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    #: Strength of this record's attachment to the cluster.
    link_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    decision_basis: Mapped[DecisionBasis] = mapped_column(
        String(_ENUM_LEN), default=DecisionBasis.PROBABILISTIC_SCORE, nullable=False
    )

    provider: Mapped[Provider] = relationship(back_populates="source_links")
    record: Mapped[SourceRecord] = relationship(back_populates="provider_link")


class ProviderIdentifier(Base, UUIDPrimaryKeyMixin):
    """A namespaced identifier on a mastered provider, with alias history."""

    __tablename__ = "provider_identifier"

    provider_id: Mapped[str] = mapped_column(
        ForeignKey("provider.id", ondelete="CASCADE"), nullable=False, index=True
    )
    system: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    value: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    identifier_type: Mapped[IdentifierType] = mapped_column(
        String(_ENUM_LEN), nullable=False, index=True
    )
    issuing_authority: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    jurisdiction: Mapped[Jurisdiction | None] = mapped_column(String(8), index=True)
    profession: Mapped[Profession | None] = mapped_column(String(_ENUM_LEN))
    status: Mapped[IdentifierStatus] = mapped_column(
        String(_ENUM_LEN), default=IdentifierStatus.ACTIVE, nullable=False
    )
    valid_from: Mapped[date | None] = mapped_column(Date)
    valid_to: Mapped[date | None] = mapped_column(Date)
    supersedes_value: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    source_codes: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    provider: Mapped[Provider] = relationship(back_populates="identifiers")

    __table_args__ = (
        UniqueConstraint("provider_id", "system", "value", name="provider_identifier_unique"),
        Index("ix_provider_identifier_lookup", "system", "value"),
    )


class ProviderName(Base, UUIDPrimaryKeyMixin):
    """A name on a mastered provider, including former names."""

    __tablename__ = "provider_name"

    provider_id: Mapped[str] = mapped_column(
        ForeignKey("provider.id", ondelete="CASCADE"), nullable=False, index=True
    )
    use: Mapped[NameUse] = mapped_column(String(_ENUM_LEN), default=NameUse.OFFICIAL, nullable=False)
    given_name: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    middle_name: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    family_name: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    full_name_key: Mapped[str] = mapped_column(String(512), default="", nullable=False, index=True)
    family_soundex: Mapped[str] = mapped_column(String(16), default="", nullable=False, index=True)
    valid_from: Mapped[date | None] = mapped_column(Date)
    valid_to: Mapped[date | None] = mapped_column(Date)
    source_codes: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    provider: Mapped[Provider] = relationship(back_populates="names")


class ProviderLocation(Base, UUIDPrimaryKeyMixin):
    """A practice location on a mastered provider."""

    __tablename__ = "provider_location"

    provider_id: Mapped[str] = mapped_column(
        ForeignKey("provider.id", ondelete="CASCADE"), nullable=False, index=True
    )
    role: Mapped[LocationRole] = mapped_column(
        String(_ENUM_LEN), default=LocationRole.PRIMARY, nullable=False
    )
    facility_name: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    street: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    unit: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    unit_type: Mapped[str] = mapped_column(String(16), default="", nullable=False)
    po_box: Mapped[str] = mapped_column(String(32), default="", nullable=False)
    city: Mapped[str] = mapped_column(String(255), default="", nullable=False, index=True)
    city_key: Mapped[str] = mapped_column(String(255), default="", nullable=False, index=True)
    jurisdiction: Mapped[Jurisdiction | None] = mapped_column(String(8), index=True)
    postal_code: Mapped[str] = mapped_column(String(6), default="", nullable=False, index=True)
    postal_formatted: Mapped[str] = mapped_column(String(8), default="", nullable=False)
    postal_fsa: Mapped[str] = mapped_column(String(3), default="", nullable=False, index=True)
    is_rural: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    phone: Mapped[str] = mapped_column(String(16), default="", nullable=False, index=True)
    phone_extension: Mapped[str] = mapped_column(String(16), default="", nullable=False)
    fax: Mapped[str] = mapped_column(String(16), default="", nullable=False)
    organisation_name: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    not_in_practice: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    valid_from: Mapped[date | None] = mapped_column(Date)
    valid_to: Mapped[date | None] = mapped_column(Date)
    validation_status: Mapped[AddressValidationStatus] = mapped_column(
        String(_ENUM_LEN), default=AddressValidationStatus.NOT_ATTEMPTED, nullable=False
    )
    source_codes: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    provider: Mapped[Provider] = relationship(back_populates="locations")

    __table_args__ = (Index("ix_provider_location_geo", "jurisdiction", "city_key", "postal_fsa"),)


class ProviderSpecialty(Base, UUIDPrimaryKeyMixin):
    """A specialty on a mastered provider."""

    __tablename__ = "provider_specialty"

    provider_id: Mapped[str] = mapped_column(
        ForeignKey("provider.id", ondelete="CASCADE"), nullable=False, index=True
    )
    code: Mapped[str | None] = mapped_column(String(128), index=True)
    display: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    raw_value: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    certifying_body: Mapped[str] = mapped_column(String(_ENUM_LEN), default="unknown", nullable=False)
    effective_date: Mapped[date | None] = mapped_column(Date)
    is_primary: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    source_codes: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    provider: Mapped[Provider] = relationship(back_populates="specialties")


# ---------------------------------------------------------------------------
# Identity resolution artefacts
# ---------------------------------------------------------------------------


class ResolutionRun(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """One execution of the identity-resolution pipeline."""

    __tablename__ = "resolution_run"

    status: Mapped[ResolutionStatus] = mapped_column(
        String(_ENUM_LEN), default=ResolutionStatus.PENDING, nullable=False, index=True
    )
    scorer: Mapped[str] = mapped_column(String(64), default="", nullable=False)
    auto_merge_threshold: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    review_threshold: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    #: Restrict the run to these source codes; empty means all.
    source_codes: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    records_considered: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    blocks_generated: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    blocks_skipped_oversized: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    pairs_generated: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    pairs_auto_matched: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    pairs_auto_rejected: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    pairs_for_review: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    clusters_created: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    clusters_split_by_constraint: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    started_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    finished_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    error_message: Mapped[str | None] = mapped_column(Text)
    requested_by: Mapped[str | None] = mapped_column(String(255))
    statistics: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

    pairs: Mapped[list[CandidatePair]] = relationship(
        back_populates="run", cascade="all, delete-orphan", passive_deletes=True
    )

    @property
    def duration_seconds(self) -> float | None:
        if self.started_at and self.finished_at:
            return (self.finished_at - self.started_at).total_seconds()
        return None


class CandidatePair(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """A scored pair of source records, with its explanation.

    The feature vector and the human-readable explanation are both persisted.
    Under PIPEDA a provider may request the personal information held about them,
    and derived data including match scores is in scope, so a score that cannot
    be explained is a compliance problem as well as an engineering one.
    """

    __tablename__ = "candidate_pair"

    run_id: Mapped[str] = mapped_column(
        ForeignKey("resolution_run.id", ondelete="CASCADE"), nullable=False, index=True
    )
    left_record_id: Mapped[str] = mapped_column(
        ForeignKey("source_record.id", ondelete="CASCADE"), nullable=False, index=True
    )
    right_record_id: Mapped[str] = mapped_column(
        ForeignKey("source_record.id", ondelete="CASCADE"), nullable=False, index=True
    )
    #: Blocking key(s) that surfaced this pair, for recall diagnostics.
    blocking_keys: Mapped[list] = mapped_column(JSON, default=list, nullable=False)

    score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False, index=True)
    #: Sum of log-likelihood ratios, before the logistic transform.
    match_weight: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    decision: Mapped[MatchDecision] = mapped_column(String(_ENUM_LEN), nullable=False, index=True)
    decision_basis: Mapped[DecisionBasis] = mapped_column(String(_ENUM_LEN), nullable=False)
    rule_name: Mapped[str] = mapped_column(String(128), default="", nullable=False)
    explanation: Mapped[list] = mapped_column(JSON, default=list, nullable=False)
    features: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

    run: Mapped[ResolutionRun] = relationship(back_populates="pairs")
    left_record: Mapped[SourceRecord] = relationship(foreign_keys=[left_record_id])
    right_record: Mapped[SourceRecord] = relationship(foreign_keys=[right_record_id])
    review_task: Mapped[ReviewTask | None] = relationship(
        back_populates="pair", cascade="all, delete-orphan", uselist=False, passive_deletes=True
    )

    __table_args__ = (
        UniqueConstraint("run_id", "left_record_id", "right_record_id", name="candidate_pair_unique"),
        CheckConstraint("left_record_id <> right_record_id", name="no_self_pair"),
        Index("ix_candidate_pair_run_decision_score", "run_id", "decision", "score"),
    )


class MatchConstraint(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """A steward assertion that overrides the automated matcher.

    ``CANNOT_LINK`` is what stops transitive closure from chaining two distinct
    clinicians together through an intermediate record, which is the failure mode
    of naive connected-component clustering.
    """

    __tablename__ = "match_constraint"

    constraint_type: Mapped[ConstraintType] = mapped_column(
        String(_ENUM_LEN), nullable=False, index=True
    )
    left_record_id: Mapped[str] = mapped_column(
        ForeignKey("source_record.id", ondelete="CASCADE"), nullable=False, index=True
    )
    right_record_id: Mapped[str] = mapped_column(
        ForeignKey("source_record.id", ondelete="CASCADE"), nullable=False, index=True
    )
    reason: Mapped[str] = mapped_column(Text, default="", nullable=False)
    created_by: Mapped[str] = mapped_column(String(255), default="", nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)

    __table_args__ = (
        UniqueConstraint(
            "left_record_id", "right_record_id", "constraint_type", name="match_constraint_unique"
        ),
        CheckConstraint("left_record_id <> right_record_id", name="no_self_constraint"),
    )


class ReviewTask(Base, UUIDPrimaryKeyMixin, TimestampMixin):
    """A pair queued for human adjudication."""

    __tablename__ = "review_task"

    candidate_pair_id: Mapped[str] = mapped_column(
        ForeignKey("candidate_pair.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        unique=True,
    )
    #: Higher first. Derived from score proximity to the auto-merge threshold and
    #: from the trust of the sources involved.
    priority: Mapped[int] = mapped_column(Integer, default=0, nullable=False, index=True)
    outcome: Mapped[ReviewOutcome | None] = mapped_column(String(_ENUM_LEN), index=True)
    reviewed_by: Mapped[str | None] = mapped_column(String(255))
    reviewed_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
    notes: Mapped[str] = mapped_column(Text, default="", nullable=False)

    pair: Mapped[CandidatePair] = relationship(back_populates="review_task")

    @property
    def is_open(self) -> bool:
        return self.outcome is None


class AuditEvent(Base, UUIDPrimaryKeyMixin):
    """Append-only provenance and access trail.

    Required both operationally and for privacy compliance: provider master data
    includes licence numbers, registration status and discipline flags, which are
    personal information rather than exempt business-contact information.
    """

    __tablename__ = "audit_event"

    occurred_at: Mapped[datetime] = mapped_column(
        UTCDateTime, default=utcnow, nullable=False, index=True
    )
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    entity_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    entity_id: Mapped[str | None] = mapped_column(String(36), index=True)
    actor: Mapped[str] = mapped_column(String(255), default="system", nullable=False)
    summary: Mapped[str] = mapped_column(String(1024), default="", nullable=False)
    detail: Mapped[dict] = mapped_column(JSON, default=dict, nullable=False)

    __table_args__ = (Index("ix_audit_entity", "entity_type", "entity_id", "occurred_at"),)


__all__ = [
    "AuditEvent",
    "CandidatePair",
    "IngestJob",
    "MatchConstraint",
    "Provider",
    "ProviderIdentifier",
    "ProviderLocation",
    "ProviderName",
    "ProviderSourceLink",
    "ProviderSpecialty",
    "RegistrySource",
    "ResolutionRun",
    "ReviewTask",
    "SourceIdentifier",
    "SourceLocation",
    "SourceName",
    "SourceRecord",
    "SourceSpecialty",
]
