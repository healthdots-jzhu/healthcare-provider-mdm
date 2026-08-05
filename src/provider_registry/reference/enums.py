"""Controlled vocabularies for the provider domain.

Design note on open vs closed vocabularies
------------------------------------------
Two of these enumerations are deliberately *open*: ``RegistrationStatus`` and
``RegistrationClass``. Live register data does not expose a closed value set --
the CPSO search payload alone returns two mutually inconsistent status
vocabularies (a coarse ``Active``/``Inactive`` field and a finer
``active``/``Expired``/``Revoked`` field, with inconsistent casing inside a
single field). Any hard-coded enum derived from an observed sample will reject
values that appear later. So the raw source value is always retained alongside a
best-effort mapping into the canonical enum, and unmapped values map to
``UNKNOWN`` rather than raising.
"""

from __future__ import annotations

from enum import StrEnum


class Jurisdiction(StrEnum):
    """Canadian provinces and territories, ISO 3166-2:CA subdivision codes."""

    AB = "AB"
    BC = "BC"
    MB = "MB"
    NB = "NB"
    NL = "NL"
    NS = "NS"
    NT = "NT"
    NU = "NU"
    ON = "ON"
    PE = "PE"
    QC = "QC"
    SK = "SK"
    YT = "YT"
    CA = "CA"  # pan-Canadian / national scope
    OUT_OF_COUNTRY = "XX"

    @property
    def is_province_or_territory(self) -> bool:
        return self not in (Jurisdiction.CA, Jurisdiction.OUT_OF_COUNTRY)


class Profession(StrEnum):
    """Regulated (and, for benefit rails, semi-regulated) provider professions.

    The private-benefits rails accept professions that have no regulatory college
    in many provinces -- TELUS eClaims lists osteopaths, sexologists,
    nutritionists, counsellors, guidance counsellors and athletic therapists. A
    licence number therefore cannot be a mandatory attribute of a provider.
    """

    PHYSICIAN = "physician"
    RESIDENT = "resident"
    PHYSICIAN_ASSISTANT = "physician_assistant"
    NURSE_PRACTITIONER = "nurse_practitioner"
    REGISTERED_NURSE = "registered_nurse"
    REGISTERED_PRACTICAL_NURSE = "registered_practical_nurse"
    REGISTERED_PSYCHIATRIC_NURSE = "registered_psychiatric_nurse"
    MIDWIFE = "midwife"
    PHARMACIST = "pharmacist"
    PHARMACY_TECHNICIAN = "pharmacy_technician"
    DENTIST = "dentist"
    DENTAL_HYGIENIST = "dental_hygienist"
    DENTURIST = "denturist"
    PHYSIOTHERAPIST = "physiotherapist"
    OCCUPATIONAL_THERAPIST = "occupational_therapist"
    CHIROPRACTOR = "chiropractor"
    PSYCHOLOGIST = "psychologist"
    PSYCHOTHERAPIST = "psychotherapist"
    SOCIAL_WORKER = "social_worker"
    OPTOMETRIST = "optometrist"
    OPTICIAN = "optician"
    DIETITIAN = "dietitian"
    MASSAGE_THERAPIST = "massage_therapist"
    ACUPUNCTURIST = "acupuncturist"
    NATUROPATHIC_DOCTOR = "naturopathic_doctor"
    CHIROPODIST = "chiropodist"
    PODIATRIST = "podiatrist"
    SPEECH_LANGUAGE_PATHOLOGIST = "speech_language_pathologist"
    AUDIOLOGIST = "audiologist"
    KINESIOLOGIST = "kinesiologist"
    RESPIRATORY_THERAPIST = "respiratory_therapist"
    PARAMEDIC = "paramedic"
    OSTEOPATH = "osteopath"
    ATHLETIC_THERAPIST = "athletic_therapist"
    COUNSELLOR = "counsellor"
    NUTRITIONIST = "nutritionist"
    UNKNOWN = "unknown"


class SourceKind(StrEnum):
    """Category of upstream registry, which drives default trust.

    College registers are the regulatory source of truth for name, status and
    specialty. Payer and private-benefit files are high-volume but lag college
    data -- HCAI freezes provider name and profession permanently at creation
    time, and CDAnet relies on the dentist self-submitting a form to change or
    suspend their identifier.
    """

    REGULATORY_COLLEGE = "regulatory_college"
    NATIONAL_REGISTRY = "national_registry"
    PROVINCIAL_PAYER = "provincial_payer"
    PRIVATE_INSURER = "private_insurer"
    BENEFITS_NETWORK = "benefits_network"
    AUTO_INSURANCE = "auto_insurance"
    HOSPITAL_CREDENTIALING = "hospital_credentialing"
    COMMERCIAL_DIRECTORY = "commercial_directory"
    INTERNAL = "internal"


class IdentifierType(StrEnum):
    """Provider identifier namespaces.

    A licence number is unique only within one (jurisdiction, profession,
    college) triple, so identifier equality is only identity evidence when the
    *system* matches too. Several of these identifiers are not stable over a
    provider's career:

    * ``CDA_UIN`` changes when a dentist becomes a certified specialist and is
      suspended when licence status changes.
    * College licence numbers can be reissued wholesale -- the College of Health
      and Care Professionals of BC reassigned every licensee a new seven-digit
      number in June 2026 when it merged its predecessor colleges' databases.
    * ``HCAI_PROVIDER`` is facility-scoped: one clinician working at three
      facilities has three HCAI provider records with no cross-facility link.
    """

    COLLEGE_LICENCE = "college_licence"
    MINC = "minc"
    PROVINCIAL_BILLING = "provincial_billing"
    PROVINCIAL_PAYEE = "provincial_payee"
    CDA_UIN = "cda_uin"
    CDA_OFFICE = "cda_office"
    HCAI_FACILITY = "hcai_facility"
    HCAI_PROVIDER = "hcai_provider"
    FSRA_SERVICE_PROVIDER_LICENCE = "fsra_service_provider_licence"
    BENEFITS_NETWORK_ID = "benefits_network_id"
    SOURCE_RECORD_ID = "source_record_id"
    OTHER = "other"

    @property
    def is_jurisdiction_scoped(self) -> bool:
        """True when the identifier's namespace is a province/profession pair."""
        return self in (
            IdentifierType.COLLEGE_LICENCE,
            IdentifierType.PROVINCIAL_BILLING,
            IdentifierType.PROVINCIAL_PAYEE,
            IdentifierType.HCAI_FACILITY,
            IdentifierType.HCAI_PROVIDER,
            IdentifierType.FSRA_SERVICE_PROVIDER_LICENCE,
        )

    @property
    def is_nationally_unique(self) -> bool:
        """True when a match on this identifier alone is strong identity evidence."""
        return self in (IdentifierType.MINC, IdentifierType.CDA_UIN)

    @property
    def is_stable_over_career(self) -> bool:
        """False for identifiers known to be reassigned or superseded in practice."""
        return self is IdentifierType.MINC


class IdentifierStatus(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    SUSPENDED = "suspended"
    EXPIRED = "expired"
    UNKNOWN = "unknown"


class RegistrationStatus(StrEnum):
    """Canonical registration status. Open vocabulary -- see module docstring."""

    ACTIVE = "active"
    SUSPENDED = "suspended"
    REVOKED = "revoked"
    RESIGNED = "resigned"
    EXPIRED = "expired"
    RETIRED = "retired"
    INACTIVE = "inactive"
    DECEASED = "deceased"
    UNKNOWN = "unknown"

    @property
    def is_currently_licensed(self) -> bool:
        return self is RegistrationStatus.ACTIVE

    @property
    def is_terminal(self) -> bool:
        """Statuses a provider does not return from, so records may be archived."""
        return self in (RegistrationStatus.DECEASED, RegistrationStatus.REVOKED)


class RegistrationClass(StrEnum):
    """Certificate/class of registration. Open vocabulary.

    Modelled on the CPSO certificate classes because they are the best-documented
    set. ``RESTRICTED`` is a derived state at CPSO: whenever non-standard terms,
    conditions and limitations are imposed on a certificate it automatically
    becomes a restricted certificate.

    ``SHORT_DURATION`` (valid up to thirty days, supervised) and
    ``ACADEMIC_VISITOR`` (up to fifteen months) are the locum-shaped classes and
    are the main source of legitimate address sharing between distinct people.
    """

    INDEPENDENT_PRACTICE = "independent_practice"
    POSTGRADUATE_EDUCATION = "postgraduate_education"
    ACADEMIC_PRACTICE = "academic_practice"
    ACADEMIC_VISITOR = "academic_visitor"
    SHORT_DURATION = "short_duration"
    RESTRICTED = "restricted"
    PROVISIONAL = "provisional"
    GENERAL = "general"
    UNKNOWN = "unknown"

    @property
    def is_transient(self) -> bool:
        """Classes with an inherently short tenure at a borrowed address."""
        return self in (
            RegistrationClass.SHORT_DURATION,
            RegistrationClass.ACADEMIC_VISITOR,
            RegistrationClass.POSTGRADUATE_EDUCATION,
        )


class NameUse(StrEnum):
    OFFICIAL = "official"
    FORMER = "former"
    ALIAS = "alias"
    PARSED = "parsed"


class LocationRole(StrEnum):
    PRIMARY = "primary"
    SECONDARY = "secondary"
    CORPORATION = "corporation"
    HOSPITAL = "hospital"
    MAILING = "mailing"


class AddressValidationStatus(StrEnum):
    NOT_ATTEMPTED = "not_attempted"
    NOT_CONFIGURED = "not_configured"
    VALIDATED = "validated"
    CORRECTED = "corrected"
    AMBIGUOUS = "ambiguous"
    NOT_FOUND = "not_found"
    SKIPPED_QUOTA = "skipped_quota"
    ERROR = "error"


class MatchDecision(StrEnum):
    AUTO_MATCH = "auto_match"
    AUTO_REJECT = "auto_reject"
    REVIEW = "review"
    CONFIRMED_MATCH = "confirmed_match"
    CONFIRMED_NON_MATCH = "confirmed_non_match"


class DecisionBasis(StrEnum):
    DETERMINISTIC_RULE = "deterministic_rule"
    PROBABILISTIC_SCORE = "probabilistic_score"
    STEWARD_REVIEW = "steward_review"
    CONSTRAINT = "constraint"


class ConstraintType(StrEnum):
    """Steward assertions that override the automated matcher."""

    MUST_LINK = "must_link"
    CANNOT_LINK = "cannot_link"


class Agreement(StrEnum):
    """Three-state field comparison outcome.

    The critical fix over a two-state (0/1) encoding: ``UNKNOWN`` means at least
    one side did not supply the field, which is *not* the same as the two sides
    disagreeing. Date of birth is not published in any Canadian public provider
    register, so a two-state encoding silently treats "neither register publishes
    DOB" as positive evidence that the two records describe different people.
    """

    AGREE = "agree"
    DISAGREE = "disagree"
    UNKNOWN = "unknown"

    @property
    def is_known(self) -> bool:
        return self is not Agreement.UNKNOWN


class ReviewOutcome(StrEnum):
    MATCH = "match"
    NON_MATCH = "non_match"
    DEFER = "defer"


class IngestStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    PARTIAL = "partial"
    FAILED = "failed"


class ResolutionStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class ConfidenceLevel(StrEnum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


__all__ = [
    "Agreement",
    "AddressValidationStatus",
    "ConfidenceLevel",
    "ConstraintType",
    "DecisionBasis",
    "IdentifierStatus",
    "IdentifierType",
    "IngestStatus",
    "Jurisdiction",
    "LocationRole",
    "MatchDecision",
    "NameUse",
    "Profession",
    "RegistrationClass",
    "RegistrationStatus",
    "ResolutionStatus",
    "ReviewOutcome",
    "SourceKind",
]
