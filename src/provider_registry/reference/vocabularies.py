"""Crosswalks from raw source values into canonical vocabularies.

Every function here is total: unmapped input yields the ``UNKNOWN`` member rather
than raising, and the caller is expected to retain the raw value. Real feeds are
not conformant. Infoway binds ``PractitionerRole.code`` and
``PractitionerRole.specialty`` with strength ``preferred``, not ``required``, and
notes that implementers "are not required to [draw codes from the specified code
system] to be considered conformant".
"""

from __future__ import annotations

import re
import unicodedata

from .enums import (
    IdentifierType,
    Jurisdiction,
    Profession,
    RegistrationClass,
    RegistrationStatus,
    SourceKind,
)


def _fold(value: str) -> str:
    """Accent-fold, collapse whitespace and casefold a label for lookup.

    Decomposition matters: a live CPSO pull returned both ``Québec`` and
    ``Quebec`` in the same ``province`` field of the same result set, and city
    dropdowns mix ``Orléans`` with unaccented variants. Stripping combining marks
    rather than deleting non-ASCII characters is what makes ``Côté`` fold to
    ``cote`` instead of ``ct``.
    """
    if not value:
        return ""
    decomposed = unicodedata.normalize("NFD", value)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    stripped = stripped.replace("'", "'")
    stripped = re.sub(r"[^0-9A-Za-z]+", " ", stripped)
    return re.sub(r"\s+", " ", stripped).strip().casefold()


# ---------------------------------------------------------------------------
# Jurisdictions
# ---------------------------------------------------------------------------

_JURISDICTION_ALIASES: dict[str, Jurisdiction] = {}


def _register_jurisdiction(jurisdiction: Jurisdiction, *aliases: str) -> None:
    for alias in aliases:
        _JURISDICTION_ALIASES[_fold(alias)] = jurisdiction


_register_jurisdiction(Jurisdiction.ON, "ON", "Ontario")
_register_jurisdiction(Jurisdiction.QC, "QC", "PQ", "Quebec", "Québec", "Que")
_register_jurisdiction(Jurisdiction.BC, "BC", "British Columbia", "Colombie-Britannique")
_register_jurisdiction(Jurisdiction.AB, "AB", "Alta", "Alberta")
_register_jurisdiction(Jurisdiction.SK, "SK", "Sask", "Saskatchewan")
_register_jurisdiction(Jurisdiction.MB, "MB", "Man", "Manitoba")
_register_jurisdiction(Jurisdiction.NS, "NS", "Nova Scotia", "Nouvelle-Ecosse", "Nouvelle-Écosse")
_register_jurisdiction(Jurisdiction.NB, "NB", "New Brunswick", "Nouveau-Brunswick")
_register_jurisdiction(Jurisdiction.PE, "PE", "PEI", "Prince Edward Island", "Ile-du-Prince-Edouard")
_register_jurisdiction(
    Jurisdiction.NL,
    "NL",
    "NF",
    "NFLD",
    "Newfoundland",
    "Newfoundland and Labrador",
    "Terre-Neuve-et-Labrador",
)
_register_jurisdiction(Jurisdiction.YT, "YT", "YK", "Yukon", "Yukon Territory")
_register_jurisdiction(
    Jurisdiction.NT, "NT", "NWT", "Northwest Territories", "Territoires du Nord-Ouest"
)
_register_jurisdiction(Jurisdiction.NU, "NU", "NVT", "Nunavut")
_register_jurisdiction(Jurisdiction.CA, "CA", "CAN", "Canada", "National", "Pan-Canadian")

# Out-of-jurisdiction values genuinely appear inside single-province registers:
# a live CPSO pull returned business addresses in Quebec, Nunavut and England.
_OUT_OF_COUNTRY_HINTS = frozenset(
    {
        "england",
        "scotland",
        "wales",
        "northern ireland",
        "united kingdom",
        "uk",
        "usa",
        "us",
        "united states",
        "australia",
        "new zealand",
        "ireland",
        "india",
        "south africa",
    }
)

# First letter of a Canadian postal code identifies the postal district, which
# outside Quebec and Ontario corresponds to an entire province or territory.
POSTAL_DISTRICT_TO_JURISDICTION: dict[str, Jurisdiction] = {
    "A": Jurisdiction.NL,
    "B": Jurisdiction.NS,
    "C": Jurisdiction.PE,
    "E": Jurisdiction.NB,
    "G": Jurisdiction.QC,
    "H": Jurisdiction.QC,
    "J": Jurisdiction.QC,
    "K": Jurisdiction.ON,
    "L": Jurisdiction.ON,
    "M": Jurisdiction.ON,
    "N": Jurisdiction.ON,
    "P": Jurisdiction.ON,
    "R": Jurisdiction.MB,
    "S": Jurisdiction.SK,
    "T": Jurisdiction.AB,
    "V": Jurisdiction.BC,
    "X": Jurisdiction.NT,  # shared with Nunavut; ambiguous by design
    "Y": Jurisdiction.YT,
}

#: Postal districts that do not map to exactly one province or territory.
AMBIGUOUS_POSTAL_DISTRICTS = frozenset({"X"})


def canonical_jurisdiction(value: str | None) -> Jurisdiction | None:
    """Map a free-text province/territory value onto a canonical code."""
    folded = _fold(value or "")
    if not folded:
        return None
    if folded in _JURISDICTION_ALIASES:
        return _JURISDICTION_ALIASES[folded]
    if folded in _OUT_OF_COUNTRY_HINTS:
        return Jurisdiction.OUT_OF_COUNTRY
    compact = folded.replace(" ", "")
    return _JURISDICTION_ALIASES.get(compact)


def jurisdiction_from_postal(postal_normalised: str | None) -> Jurisdiction | None:
    """Infer a jurisdiction from a normalised postal code's first character.

    Returns ``None`` for the shared NT/NU district rather than guessing.
    """
    if not postal_normalised:
        return None
    district = postal_normalised[0].upper()
    if district in AMBIGUOUS_POSTAL_DISTRICTS:
        return None
    return POSTAL_DISTRICT_TO_JURISDICTION.get(district)


# ---------------------------------------------------------------------------
# Registration status
# ---------------------------------------------------------------------------

_STATUS_ALIASES: dict[str, RegistrationStatus] = {}


def _register_status(status: RegistrationStatus, *aliases: str) -> None:
    for alias in aliases:
        _STATUS_ALIASES[_fold(alias)] = status


_register_status(
    RegistrationStatus.ACTIVE,
    "active",
    "Active",
    "registered",
    "in good standing",
    "practising",
    "practicing",
    "current",
    "licensed",
    "en exercice",
    "actif",
)
_register_status(
    RegistrationStatus.SUSPENDED, "suspended", "suspension", "suspendu", "licence suspended"
)
_register_status(RegistrationStatus.REVOKED, "revoked", "revocation", "revoque", "cancelled")
_register_status(
    RegistrationStatus.RESIGNED, "resigned", "resignation", "voluntarily resigned", "demission"
)
_register_status(RegistrationStatus.EXPIRED, "expired", "lapsed", "not renewed", "expire")
_register_status(RegistrationStatus.RETIRED, "retired", "retraite", "provisional retired")
_register_status(
    RegistrationStatus.INACTIVE, "inactive", "non-practising", "non practising", "inactif", "dormant"
)
_register_status(RegistrationStatus.DECEASED, "deceased", "died", "decede")


def canonical_status(*values: str | None) -> RegistrationStatus:
    """Reconcile one or more raw status labels into a canonical status.

    Sources routinely publish two disagreeing status fields on the same record: a
    coarse ``Active``/``Inactive`` flag alongside a finer
    ``active``/``Expired``/``Revoked`` label. The finer, more specific value wins,
    so pass fields in order of increasing specificity.
    """
    resolved = RegistrationStatus.UNKNOWN
    for value in values:
        folded = _fold(value or "")
        if not folded:
            continue
        candidate = _STATUS_ALIASES.get(folded)
        if candidate is None:
            # Substring fallback for labels such as "Suspended - fee arrears".
            for alias, status in _STATUS_ALIASES.items():
                if alias and alias in folded:
                    candidate = status
                    break
        if candidate is None:
            continue
        if resolved is RegistrationStatus.UNKNOWN:
            resolved = candidate
        elif _status_specificity(candidate) > _status_specificity(resolved):
            resolved = candidate
    return resolved


def _status_specificity(status: RegistrationStatus) -> int:
    """Rank how informative a status value is; higher wins a conflict."""
    if status in (RegistrationStatus.ACTIVE, RegistrationStatus.INACTIVE):
        return 1
    if status is RegistrationStatus.UNKNOWN:
        return 0
    return 2


# ---------------------------------------------------------------------------
# Registration class
# ---------------------------------------------------------------------------

_CLASS_ALIASES: dict[str, RegistrationClass] = {}


def _register_class(registration_class: RegistrationClass, *aliases: str) -> None:
    for alias in aliases:
        _CLASS_ALIASES[_fold(alias)] = registration_class


_register_class(
    RegistrationClass.INDEPENDENT_PRACTICE,
    "independent practice",
    "independent practice certificate",
    "full",
    "full licence",
    "full license",
)
_register_class(
    RegistrationClass.POSTGRADUATE_EDUCATION,
    "postgraduate education",
    "postgraduate",
    "resident",
    "residency",
    "educational",
)
_register_class(RegistrationClass.ACADEMIC_PRACTICE, "academic practice", "academic")
_register_class(RegistrationClass.ACADEMIC_VISITOR, "academic visitor", "visiting")
_register_class(RegistrationClass.SHORT_DURATION, "short duration", "locum", "temporary", "casual")
_register_class(RegistrationClass.RESTRICTED, "restricted", "restricted certificate", "conditional")
_register_class(RegistrationClass.PROVISIONAL, "provisional", "provisional certificate")
_register_class(RegistrationClass.GENERAL, "general", "general certificate", "general class")


def canonical_registration_class(value: str | None) -> RegistrationClass:
    folded = _fold(value or "")
    if not folded:
        return RegistrationClass.UNKNOWN
    if folded in _CLASS_ALIASES:
        return _CLASS_ALIASES[folded]
    for alias, registration_class in _CLASS_ALIASES.items():
        if alias and alias in folded:
            return registration_class
    return RegistrationClass.UNKNOWN


# ---------------------------------------------------------------------------
# Professions
# ---------------------------------------------------------------------------

_PROFESSION_ALIASES: dict[str, Profession] = {}


def _register_profession(profession: Profession, *aliases: str) -> None:
    for alias in aliases:
        _PROFESSION_ALIASES[_fold(alias)] = profession


_register_profession(
    Profession.PHYSICIAN,
    "physician",
    "physicians",
    "doctor",
    "medical doctor",
    "md",
    "medecin",
    "physician and surgeon",
    "surgeon",
)
_register_profession(Profession.RESIDENT, "resident", "postgraduate trainee", "resident physician")
_register_profession(Profession.PHYSICIAN_ASSISTANT, "physician assistant", "pa")
_register_profession(Profession.NURSE_PRACTITIONER, "nurse practitioner", "np", "rn ec")
_register_profession(
    Profession.REGISTERED_NURSE, "registered nurse", "rn", "nurse", "infirmiere", "infirmier"
)
_register_profession(
    Profession.REGISTERED_PRACTICAL_NURSE,
    "registered practical nurse",
    "rpn",
    "licensed practical nurse",
    "lpn",
    "practical nurse",
)
_register_profession(
    Profession.REGISTERED_PSYCHIATRIC_NURSE, "registered psychiatric nurse", "rpn psychiatric"
)
_register_profession(Profession.MIDWIFE, "midwife", "registered midwife", "sage femme")
_register_profession(Profession.PHARMACIST, "pharmacist", "pharmacien", "rph")
_register_profession(Profession.PHARMACY_TECHNICIAN, "pharmacy technician", "rpht")
_register_profession(Profession.DENTIST, "dentist", "dentiste", "dds", "dmd", "doctor of dental")
_register_profession(Profession.DENTAL_HYGIENIST, "dental hygienist", "rdh")
_register_profession(Profession.DENTURIST, "denturist")
_register_profession(
    Profession.PHYSIOTHERAPIST,
    "physiotherapist",
    "physical therapist",
    "physiotherapy",
    "pt",
    "physiotherapeute",
)
_register_profession(
    Profession.OCCUPATIONAL_THERAPIST, "occupational therapist", "ot", "ergotherapeute"
)
_register_profession(Profession.CHIROPRACTOR, "chiropractor", "chiropractic", "dc", "chiropraticien")
_register_profession(Profession.PSYCHOLOGIST, "psychologist", "psychologue", "psychology")
_register_profession(
    Profession.PSYCHOTHERAPIST,
    "psychotherapist",
    "registered psychotherapist",
    "counselling therapist",
)
_register_profession(Profession.SOCIAL_WORKER, "social worker", "rsw", "travailleur social")
_register_profession(Profession.OPTOMETRIST, "optometrist", "od", "optometriste")
_register_profession(Profession.OPTICIAN, "optician", "opticien")
_register_profession(Profession.DIETITIAN, "dietitian", "dietician", "rd", "dietetiste")
_register_profession(
    Profession.MASSAGE_THERAPIST, "massage therapist", "rmt", "massotherapeute", "massage therapy"
)
_register_profession(Profession.ACUPUNCTURIST, "acupuncturist", "acupuncture", "r ac")
_register_profession(
    Profession.NATUROPATHIC_DOCTOR,
    "naturopathic doctor",
    "naturopath",
    "nd",
    "naturopathic physician",
)
_register_profession(Profession.CHIROPODIST, "chiropodist")
_register_profession(Profession.PODIATRIST, "podiatrist", "podiatry")
_register_profession(
    Profession.SPEECH_LANGUAGE_PATHOLOGIST,
    "speech language pathologist",
    "slp",
    "speech therapist",
    "orthophoniste",
)
_register_profession(Profession.AUDIOLOGIST, "audiologist", "audiologiste")
_register_profession(Profession.KINESIOLOGIST, "kinesiologist", "kinesiology")
_register_profession(Profession.RESPIRATORY_THERAPIST, "respiratory therapist", "rrt")
_register_profession(Profession.PARAMEDIC, "paramedic", "primary care paramedic")
_register_profession(Profession.OSTEOPATH, "osteopath", "osteopathic manual practitioner")
_register_profession(Profession.ATHLETIC_THERAPIST, "athletic therapist", "cat c")
_register_profession(Profession.COUNSELLOR, "counsellor", "counselor", "guidance counsellor")
_register_profession(Profession.NUTRITIONIST, "nutritionist", "nutritionniste")


def canonical_profession(value: str | None) -> Profession:
    folded = _fold(value or "")
    if not folded:
        return Profession.UNKNOWN
    if folded in _PROFESSION_ALIASES:
        return _PROFESSION_ALIASES[folded]
    for alias, profession in _PROFESSION_ALIASES.items():
        if len(alias) > 3 and alias in folded:
            return profession
    return Profession.UNKNOWN


# ---------------------------------------------------------------------------
# Source kinds and identifier types
# ---------------------------------------------------------------------------

_SOURCE_KIND_TRUST: dict[SourceKind, float] = {
    # College registers are the regulatory source of truth for name, status and
    # specialty. They are low volume and lag only by their own publication cycle.
    SourceKind.REGULATORY_COLLEGE: 0.98,
    SourceKind.NATIONAL_REGISTRY: 0.95,
    # Payer files are authoritative for billing identifiers and practice
    # locations but derive identity attributes second-hand.
    SourceKind.PROVINCIAL_PAYER: 0.85,
    SourceKind.HOSPITAL_CREDENTIALING: 0.80,
    # Private benefit rails validate once at registration with no documented
    # continuous re-verification.
    SourceKind.BENEFITS_NETWORK: 0.65,
    SourceKind.PRIVATE_INSURER: 0.60,
    # HCAI freezes provider name and profession permanently at creation time, so
    # its identity attributes are the least reliable of any rail.
    SourceKind.AUTO_INSURANCE: 0.45,
    SourceKind.COMMERCIAL_DIRECTORY: 0.50,
    SourceKind.INTERNAL: 0.40,
}


def default_trust(kind: SourceKind) -> float:
    """Default survivorship trust weight for a source kind."""
    return _SOURCE_KIND_TRUST.get(kind, 0.5)


_IDENTIFIER_TYPE_ALIASES: dict[str, IdentifierType] = {
    "licence": IdentifierType.COLLEGE_LICENCE,
    "license": IdentifierType.COLLEGE_LICENCE,
    "college licence": IdentifierType.COLLEGE_LICENCE,
    "college license": IdentifierType.COLLEGE_LICENCE,
    "registration number": IdentifierType.COLLEGE_LICENCE,
    "registration": IdentifierType.COLLEGE_LICENCE,
    "cpso": IdentifierType.COLLEGE_LICENCE,
    "cpso number": IdentifierType.COLLEGE_LICENCE,
    "minc": IdentifierType.MINC,
    "billing": IdentifierType.PROVINCIAL_BILLING,
    "billing number": IdentifierType.PROVINCIAL_BILLING,
    "ohip": IdentifierType.PROVINCIAL_BILLING,
    "practitioner number": IdentifierType.PROVINCIAL_BILLING,
    "prac id": IdentifierType.PROVINCIAL_BILLING,
    "payee": IdentifierType.PROVINCIAL_PAYEE,
    "payment number": IdentifierType.PROVINCIAL_PAYEE,
    "uin": IdentifierType.CDA_UIN,
    "cda uin": IdentifierType.CDA_UIN,
    "office number": IdentifierType.CDA_OFFICE,
    "hcai facility": IdentifierType.HCAI_FACILITY,
    "facility registry number": IdentifierType.HCAI_FACILITY,
    "hcai provider": IdentifierType.HCAI_PROVIDER,
    "fsra": IdentifierType.FSRA_SERVICE_PROVIDER_LICENCE,
    "service provider licence": IdentifierType.FSRA_SERVICE_PROVIDER_LICENCE,
    "eclaims": IdentifierType.BENEFITS_NETWORK_ID,
    "provider id": IdentifierType.BENEFITS_NETWORK_ID,
}


def canonical_identifier_type(value: str | None) -> IdentifierType:
    folded = _fold(value or "")
    if not folded:
        return IdentifierType.OTHER
    try:
        return IdentifierType(folded.replace(" ", "_"))
    except ValueError:
        pass
    return _IDENTIFIER_TYPE_ALIASES.get(folded, IdentifierType.OTHER)


__all__ = [
    "AMBIGUOUS_POSTAL_DISTRICTS",
    "POSTAL_DISTRICT_TO_JURISDICTION",
    "canonical_identifier_type",
    "canonical_jurisdiction",
    "canonical_profession",
    "canonical_registration_class",
    "canonical_status",
    "default_trust",
    "jurisdiction_from_postal",
]
