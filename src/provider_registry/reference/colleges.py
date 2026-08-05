"""Regulatory college catalogue and identifier namespaces.

Why a college is its own entity
-------------------------------
``college_id`` cannot be derived from ``(jurisdiction, profession)``:

* British Columbia amalgamated its health colleges. The College of Health and
  Care Professionals of BC regulates nine professions (audiologists, dietitians,
  hearing instrument practitioners, occupational therapists, opticians,
  optometrists, physical therapists, psychologists, speech-language
  pathologists). The College of Complementary Health Professionals of BC covers
  chiropractors, massage therapists, naturopathic physicians and TCM
  practitioners/acupuncturists.
* One nursing regulator, the College of Nurses of the Northwest Territories and
  Nunavut, spans two territories.
* Yukon, NWT and Nunavut use government offices rather than colleges as the
  physician and pharmacy registrars.

Identifier namespaces
---------------------
``naming_system`` values follow Canada Health Infoway's Canadian URI Registry
convention ``ca-{province}-license-{profession}``, published as FHIR
``NamingSystem`` resources under
``https://fhir.infoway-inforoute.ca/NamingSystem/``. Using these URIs as the
``identifier.system`` makes a licence number unique only within its own
namespace, which is the correct semantics.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .enums import IdentifierType, Jurisdiction, Profession

INFOWAY_NAMING_SYSTEM_BASE = "https://fhir.infoway-inforoute.ca/NamingSystem"


def infoway_naming_system(slug: str) -> str:
    """Build a Canadian URI Registry NamingSystem URI from its registry slug."""
    return f"{INFOWAY_NAMING_SYSTEM_BASE}/{slug}"


@dataclass(frozen=True, slots=True)
class LicenceFormat:
    """Observed shape of a college's registration number.

    ``pattern`` is advisory only. It is used to *score* plausibility and to warn
    during ingestion, never to reject a record. Published format documentation
    goes stale: secondary sources still describe the CPSO number as "your
    5-digit CPSO number", but a live sample of the CPSO register returns both
    5-digit and 6-digit numbers (older registrants have 5 digits, newer ones 6),
    numeric-only and never zero-padded.
    """

    min_length: int | None = None
    max_length: int | None = None
    numeric_only: bool = False
    zero_padded: bool = False
    notes: str = ""

    def plausible(self, normalised: str) -> bool:
        if not normalised:
            return False
        if self.numeric_only and not normalised.isdigit():
            return False
        if self.min_length is not None and len(normalised) < self.min_length:
            return False
        if self.max_length is not None and len(normalised) > self.max_length:
            return False
        return True


@dataclass(frozen=True, slots=True)
class College:
    """A regulatory body that issues registration numbers."""

    code: str
    name: str
    jurisdictions: tuple[Jurisdiction, ...]
    professions: tuple[Profession, ...]
    naming_systems: dict[Profession, str] = field(default_factory=dict)
    licence_format: LicenceFormat = field(default_factory=LicenceFormat)
    french_name: str | None = None
    former_names: tuple[str, ...] = ()
    publishes_date_of_birth: bool = False
    publishes_former_names: bool = False
    notes: str = ""

    def naming_system_for(self, profession: Profession) -> str | None:
        return self.naming_systems.get(profession)


# ---------------------------------------------------------------------------
# Physician regulators (13 jurisdictions). Yukon, NWT and Nunavut are
# government registries, not colleges.
# ---------------------------------------------------------------------------

_PHYSICIAN_COLLEGES: tuple[College, ...] = (
    College(
        code="CPSO",
        name="College of Physicians and Surgeons of Ontario",
        jurisdictions=(Jurisdiction.ON,),
        professions=(Profession.PHYSICIAN, Profession.RESIDENT),
        naming_systems={
            Profession.PHYSICIAN: infoway_naming_system("ca-on-license-physician"),
            Profession.RESIDENT: infoway_naming_system("ca-on-license-physician"),
        },
        licence_format=LicenceFormat(
            min_length=5,
            max_length=6,
            numeric_only=True,
            zero_padded=False,
            notes=(
                "Measured against the live public register: 5 or 6 digits, numeric only, "
                "no prefix, no check digit, never zero-padded. Do not left-pad."
            ),
        ),
        publishes_date_of_birth=False,
        publishes_former_names=True,
        notes=(
            "Publishes only the most recent former name, and omits name changes not "
            "used for practice purposes. Maintains a separate Physician Assistant "
            "register with its own numbering."
        ),
    ),
    College(
        code="CMQ",
        name="Collège des médecins du Québec",
        french_name="Collège des médecins du Québec",
        jurisdictions=(Jurisdiction.QC,),
        professions=(Profession.PHYSICIAN, Profession.RESIDENT),
        naming_systems={Profession.PHYSICIAN: infoway_naming_system("ca-qc-license-physician")},
        licence_format=LicenceFormat(notes="Permit number format not publicly confirmed."),
        notes="Directory is credential-gated; a negotiated feed is required rather than scraping.",
    ),
    College(
        code="CPSBC",
        name="College of Physicians and Surgeons of British Columbia",
        jurisdictions=(Jurisdiction.BC,),
        professions=(Profession.PHYSICIAN, Profession.RESIDENT),
        naming_systems={Profession.PHYSICIAN: infoway_naming_system("ca-bc-license-physician")},
    ),
    College(
        code="CPSA",
        name="College of Physicians and Surgeons of Alberta",
        jurisdictions=(Jurisdiction.AB,),
        professions=(Profession.PHYSICIAN, Profession.RESIDENT),
        naming_systems={Profession.PHYSICIAN: infoway_naming_system("ca-ab-license-physician")},
    ),
    College(
        code="CPSS",
        name="College of Physicians and Surgeons of Saskatchewan",
        jurisdictions=(Jurisdiction.SK,),
        professions=(Profession.PHYSICIAN,),
        naming_systems={Profession.PHYSICIAN: infoway_naming_system("ca-sk-license-physician")},
    ),
    College(
        code="CPSM",
        name="College of Physicians and Surgeons of Manitoba",
        jurisdictions=(Jurisdiction.MB,),
        professions=(Profession.PHYSICIAN,),
        naming_systems={Profession.PHYSICIAN: infoway_naming_system("ca-mb-license-physician")},
    ),
    College(
        code="CPSNB",
        name="College of Physicians and Surgeons of New Brunswick",
        jurisdictions=(Jurisdiction.NB,),
        professions=(Profession.PHYSICIAN,),
        naming_systems={Profession.PHYSICIAN: infoway_naming_system("ca-nb-license-physician")},
    ),
    College(
        code="CPSNS",
        name="College of Physicians and Surgeons of Nova Scotia",
        jurisdictions=(Jurisdiction.NS,),
        professions=(Profession.PHYSICIAN,),
        naming_systems={Profession.PHYSICIAN: infoway_naming_system("ca-ns-license-physician")},
    ),
    College(
        code="CPSPEI",
        name="College of Physicians and Surgeons of Prince Edward Island",
        jurisdictions=(Jurisdiction.PE,),
        professions=(Profession.PHYSICIAN,),
        naming_systems={Profession.PHYSICIAN: infoway_naming_system("ca-pe-license-physician")},
    ),
    College(
        code="CPSNL",
        name="College of Physicians and Surgeons of Newfoundland and Labrador",
        jurisdictions=(Jurisdiction.NL,),
        professions=(Profession.PHYSICIAN,),
        naming_systems={Profession.PHYSICIAN: infoway_naming_system("ca-nl-license-physician")},
    ),
    College(
        code="YMC",
        name="Yukon Medical Council",
        jurisdictions=(Jurisdiction.YT,),
        professions=(Profession.PHYSICIAN,),
        notes="A medical council rather than a college.",
    ),
    College(
        code="NT-PLO",
        name="Professional Licensing, Government of the Northwest Territories",
        jurisdictions=(Jurisdiction.NT,),
        professions=(Profession.PHYSICIAN, Profession.PHARMACIST),
        notes="Government office acting as registrar, not a college.",
    ),
    College(
        code="NU-HP",
        name="Health Professions, Government of Nunavut",
        jurisdictions=(Jurisdiction.NU,),
        professions=(Profession.PHYSICIAN, Profession.PHARMACIST),
        notes="Government office acting as registrar for several professions.",
    ),
)

# ---------------------------------------------------------------------------
# Nursing regulators. Note that RPNs/LPNs and registered psychiatric nurses are
# regulated separately from RNs in several provinces: "nurse" is not one
# namespace.
# ---------------------------------------------------------------------------

_NURSING_COLLEGES: tuple[College, ...] = (
    College(
        code="CNO",
        name="College of Nurses of Ontario",
        jurisdictions=(Jurisdiction.ON,),
        professions=(
            Profession.REGISTERED_NURSE,
            Profession.REGISTERED_PRACTICAL_NURSE,
            Profession.NURSE_PRACTITIONER,
        ),
        naming_systems={
            Profession.REGISTERED_NURSE: infoway_naming_system("ca-on-license-registered-nurse"),
            Profession.NURSE_PRACTITIONER: infoway_naming_system("ca-on-license-registered-nurse"),
            Profession.REGISTERED_PRACTICAL_NURSE: infoway_naming_system(
                "ca-on-license-practical-nurse"
            ),
        },
        notes=(
            "Regulates registered nurses, registered practical nurses and nurse "
            "practitioners. Does NOT register physicians -- a physician record "
            "attributed to CNO is a source-mapping error."
        ),
    ),
    College(
        code="BCCNM",
        name="British Columbia College of Nurses and Midwives",
        jurisdictions=(Jurisdiction.BC,),
        professions=(
            Profession.REGISTERED_NURSE,
            Profession.NURSE_PRACTITIONER,
            Profession.REGISTERED_PRACTICAL_NURSE,
            Profession.REGISTERED_PSYCHIATRIC_NURSE,
            Profession.MIDWIFE,
        ),
        naming_systems={
            Profession.REGISTERED_NURSE: infoway_naming_system("ca-bc-license-nurse"),
            Profession.MIDWIFE: infoway_naming_system("ca-bc-license-midwife"),
            Profession.REGISTERED_PSYCHIATRIC_NURSE: infoway_naming_system(
                "ca-bc-license-psychiatric-nurse"
            ),
        },
    ),
    College(
        code="CRNA",
        name="College of Registered Nurses of Alberta",
        jurisdictions=(Jurisdiction.AB,),
        professions=(Profession.REGISTERED_NURSE, Profession.NURSE_PRACTITIONER),
        former_names=("College and Association of Registered Nurses of Alberta",),
        naming_systems={
            Profession.REGISTERED_NURSE: infoway_naming_system("ca-ab-license-registered-nurse")
        },
    ),
    College(
        code="OIIQ",
        name="Ordre des infirmières et infirmiers du Québec",
        french_name="Ordre des infirmières et infirmiers du Québec",
        jurisdictions=(Jurisdiction.QC,),
        professions=(Profession.REGISTERED_NURSE, Profession.NURSE_PRACTITIONER),
    ),
    College(
        code="CANNN",
        name="College of Nurses of the Northwest Territories and Nunavut",
        jurisdictions=(Jurisdiction.NT, Jurisdiction.NU),
        professions=(Profession.REGISTERED_NURSE, Profession.NURSE_PRACTITIONER),
        notes="One regulator spanning two territories.",
    ),
    College(
        code="CRNS",
        name="College of Registered Nurses of Saskatchewan",
        jurisdictions=(Jurisdiction.SK,),
        professions=(Profession.REGISTERED_NURSE, Profession.NURSE_PRACTITIONER),
    ),
    College(
        code="CRNM",
        name="College of Registered Nurses of Manitoba",
        jurisdictions=(Jurisdiction.MB,),
        professions=(Profession.REGISTERED_NURSE, Profession.NURSE_PRACTITIONER),
    ),
    College(
        code="NSCN",
        name="Nova Scotia College of Nursing",
        jurisdictions=(Jurisdiction.NS,),
        professions=(
            Profession.REGISTERED_NURSE,
            Profession.NURSE_PRACTITIONER,
            Profession.REGISTERED_PRACTICAL_NURSE,
        ),
    ),
    College(
        code="NLCN",
        name="Newfoundland and Labrador College of Nurses",
        jurisdictions=(Jurisdiction.NL,),
        professions=(Profession.REGISTERED_NURSE, Profession.NURSE_PRACTITIONER),
    ),
)

# ---------------------------------------------------------------------------
# Pharmacy, dental and allied health, including the amalgamated BC colleges.
# ---------------------------------------------------------------------------

_OTHER_COLLEGES: tuple[College, ...] = (
    College(
        code="OCP",
        name="Ontario College of Pharmacists",
        jurisdictions=(Jurisdiction.ON,),
        professions=(Profession.PHARMACIST, Profession.PHARMACY_TECHNICIAN),
        naming_systems={
            Profession.PHARMACIST: infoway_naming_system("ca-on-license-pharmacist"),
        },
        notes=(
            "The registration number is referred to as the 'OCP Number'. Format not "
            "publicly confirmed. The Canadian Pharmacists Association (CPhA) is a "
            "professional association, not a regulator, and issues no licence numbers."
        ),
    ),
    College(
        code="ACP",
        name="Alberta College of Pharmacy",
        jurisdictions=(Jurisdiction.AB,),
        professions=(Profession.PHARMACIST, Profession.PHARMACY_TECHNICIAN),
        former_names=("Alberta College of Pharmacists",),
        naming_systems={
            Profession.PHARMACIST: infoway_naming_system("ca-ab-license-pharmacist"),
        },
    ),
    College(
        code="CPBC",
        name="College of Pharmacists of British Columbia",
        jurisdictions=(Jurisdiction.BC,),
        professions=(Profession.PHARMACIST, Profession.PHARMACY_TECHNICIAN),
        naming_systems={
            Profession.PHARMACIST: infoway_naming_system("ca-bc-license-pharmacist"),
        },
    ),
    College(
        code="OPQ",
        name="Ordre des pharmaciens du Québec",
        french_name="Ordre des pharmaciens du Québec",
        jurisdictions=(Jurisdiction.QC,),
        professions=(Profession.PHARMACIST,),
    ),
    College(
        code="RCDSO",
        name="Royal College of Dental Surgeons of Ontario",
        jurisdictions=(Jurisdiction.ON,),
        professions=(Profession.DENTIST,),
        naming_systems={Profession.DENTIST: infoway_naming_system("ca-on-license-dentist")},
        notes=(
            "Register updates for practice address and telephone lag by 3-5 business "
            "days by design, and the College disclaims accuracy warranties."
        ),
    ),
    College(
        code="BCCOHP",
        name="British Columbia College of Oral Health Professionals",
        jurisdictions=(Jurisdiction.BC,),
        professions=(
            Profession.DENTIST,
            Profession.DENTAL_HYGIENIST,
            Profession.DENTURIST,
        ),
        former_names=("College of Dental Surgeons of British Columbia",),
        naming_systems={Profession.DENTIST: infoway_naming_system("ca-bc-license-dentist")},
    ),
    College(
        code="CHCPBC",
        name="College of Health and Care Professionals of British Columbia",
        jurisdictions=(Jurisdiction.BC,),
        professions=(
            Profession.AUDIOLOGIST,
            Profession.DIETITIAN,
            Profession.OCCUPATIONAL_THERAPIST,
            Profession.OPTICIAN,
            Profession.OPTOMETRIST,
            Profession.PHYSIOTHERAPIST,
            Profession.PSYCHOLOGIST,
            Profession.SPEECH_LANGUAGE_PATHOLOGIST,
        ),
        former_names=(
            "College of Psychologists of British Columbia",
            "College of Optometrists of British Columbia",
            "College of Opticians of British Columbia",
            "College of Physical Therapists of British Columbia",
            "College of Occupational Therapists of British Columbia",
            "College of Speech and Hearing Health Professionals of British Columbia",
            "College of Dietitians of British Columbia",
        ),
        naming_systems={
            Profession.PSYCHOLOGIST: infoway_naming_system("ca-bc-license-psychologist"),
            Profession.OPTOMETRIST: infoway_naming_system("ca-bc-license-optometrist"),
            Profession.OPTICIAN: infoway_naming_system("ca-bc-license-optician"),
            Profession.PHYSIOTHERAPIST: infoway_naming_system("ca-bc-license-physiotherapist"),
        },
        licence_format=LicenceFormat(
            min_length=7,
            max_length=7,
            numeric_only=True,
            notes=(
                "In June 2026 CHCPBC consolidated its predecessor colleges into one "
                "database and reassigned EVERY licensee a new seven-digit number. Records "
                "sourced before that date carry the predecessor college's number, so an "
                "identifier alias chain is mandatory for BC allied health."
            ),
        ),
        notes="Regulates nine professions under one licensing namespace.",
    ),
    College(
        code="CCHPBC",
        name="College of Complementary Health Professionals of British Columbia",
        jurisdictions=(Jurisdiction.BC,),
        professions=(
            Profession.CHIROPRACTOR,
            Profession.MASSAGE_THERAPIST,
            Profession.NATUROPATHIC_DOCTOR,
            Profession.ACUPUNCTURIST,
        ),
        former_names=(
            "College of Chiropractors of British Columbia",
            "College of Massage Therapists of British Columbia",
            "College of Naturopathic Physicians of British Columbia",
            "College of Traditional Chinese Medicine Practitioners and Acupuncturists of "
            "British Columbia",
        ),
        naming_systems={
            Profession.CHIROPRACTOR: infoway_naming_system("ca-bc-license-chiropractor"),
        },
    ),
    College(
        code="CPO-PT",
        name="College of Physiotherapists of Ontario",
        jurisdictions=(Jurisdiction.ON,),
        professions=(Profession.PHYSIOTHERAPIST,),
        naming_systems={
            Profession.PHYSIOTHERAPIST: infoway_naming_system("ca-on-license-physiotherapist")
        },
    ),
    College(
        code="CPO-PSY",
        name="College of Psychologists and Behaviour Analysts of Ontario",
        jurisdictions=(Jurisdiction.ON,),
        professions=(Profession.PSYCHOLOGIST,),
        former_names=("College of Psychologists of Ontario",),
        naming_systems={
            Profession.PSYCHOLOGIST: infoway_naming_system("ca-on-license-psychologist")
        },
    ),
    College(
        code="CCO",
        name="College of Chiropractors of Ontario",
        jurisdictions=(Jurisdiction.ON,),
        professions=(Profession.CHIROPRACTOR,),
        naming_systems={
            Profession.CHIROPRACTOR: infoway_naming_system("ca-on-license-chiropractor")
        },
    ),
    College(
        code="CMTO",
        name="College of Massage Therapists of Ontario",
        jurisdictions=(Jurisdiction.ON,),
        professions=(Profession.MASSAGE_THERAPIST,),
    ),
    College(
        code="COO",
        name="College of Optometrists of Ontario",
        jurisdictions=(Jurisdiction.ON,),
        professions=(Profession.OPTOMETRIST,),
        naming_systems={Profession.OPTOMETRIST: infoway_naming_system("ca-on-license-optometrist")},
    ),
    College(
        code="CRPO",
        name="College of Registered Psychotherapists of Ontario",
        jurisdictions=(Jurisdiction.ON,),
        professions=(Profession.PSYCHOTHERAPIST,),
    ),
    College(
        code="COTO",
        name="College of Occupational Therapists of Ontario",
        jurisdictions=(Jurisdiction.ON,),
        professions=(Profession.OCCUPATIONAL_THERAPIST,),
    ),
)

COLLEGES: tuple[College, ...] = _PHYSICIAN_COLLEGES + _NURSING_COLLEGES + _OTHER_COLLEGES

COLLEGES_BY_CODE: dict[str, College] = {c.code: c for c in COLLEGES}


# ---------------------------------------------------------------------------
# Non-college identifier namespaces (payer, benefits and auto-insurance rails).
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IdentifierNamespace:
    """A non-college identifier system."""

    system: str
    label: str
    identifier_type: IdentifierType
    jurisdiction: Jurisdiction
    format: LicenceFormat = field(default_factory=LicenceFormat)
    notes: str = ""


MINC_SYSTEM = "https://www.minc-nimc.ca/minc"

IDENTIFIER_NAMESPACES: tuple[IdentifierNamespace, ...] = (
    IdentifierNamespace(
        system=MINC_SYSTEM,
        label="Medical Identification Number for Canada",
        identifier_type=IdentifierType.MINC,
        jurisdiction=Jurisdiction.CA,
        format=LicenceFormat(
            min_length=12,
            max_length=12,
            notes=(
                "12 characters: 2-letter country code (CA) + 2-letter profession code "
                "(MD) + 7-digit serial + 1 check digit, e.g. CAMD-1234-5679. Assigned "
                "once and never reassigned, even after death. Physicians only, and not "
                "public -- access is consent-gated."
            ),
        ),
        notes="The only stable cross-jurisdiction physician key in Canada.",
    ),
    IdentifierNamespace(
        system="https://www.ontario.ca/ohip/billing-number",
        label="OHIP billing number",
        identifier_type=IdentifierType.PROVINCIAL_BILLING,
        jurisdiction=Jurisdiction.ON,
        format=LicenceFormat(min_length=6, max_length=6, numeric_only=True),
        notes="Distinct from and dependent on the CPSO number; separate lifecycle.",
    ),
    IdentifierNamespace(
        system="https://www2.gov.bc.ca/msp/practitioner-number",
        label="BC MSP practitioner number",
        identifier_type=IdentifierType.PROVINCIAL_BILLING,
        jurisdiction=Jurisdiction.BC,
        format=LicenceFormat(min_length=5, max_length=5, numeric_only=True),
        notes=(
            "Identifies the practitioner who rendered the service and is permanent. A "
            "separate payment/payee number identifies who is paid, so one practitioner "
            "number may carry several payee IDs. Validity is contingent on continued "
            "CPSBC licensure."
        ),
    ),
    IdentifierNamespace(
        system="https://www2.gov.bc.ca/msp/payee-number",
        label="BC MSP payment (payee) number",
        identifier_type=IdentifierType.PROVINCIAL_PAYEE,
        jurisdiction=Jurisdiction.BC,
        notes="Identifies the person or group receiving payment, not the renderer.",
    ),
    IdentifierNamespace(
        system=infoway_naming_system("ca-ab-health-service-provider-id"),
        label="Alberta AHCIP PRAC ID",
        identifier_type=IdentifierType.PROVINCIAL_BILLING,
        jurisdiction=Jurisdiction.AB,
        format=LicenceFormat(min_length=9, max_length=9, numeric_only=True),
        notes="Paired with a separate Business Arrangement (BA) number.",
    ),
    IdentifierNamespace(
        system="https://www.cda-adc.ca/cdanet/uin",
        label="CDA Unique Identification Number",
        identifier_type=IdentifierType.CDA_UIN,
        jurisdiction=Jurisdiction.CA,
        format=LicenceFormat(min_length=9, max_length=9, numeric_only=True),
        notes=(
            "9-digit CDA-assigned dentist provider number. NOT stable: it changes when "
            "a dentist becomes a certified specialist and is suspended on a licence "
            "status change. Locums and associates always bill under their own UIN, "
            "never the host dentist's."
        ),
    ),
    IdentifierNamespace(
        system="https://www.cda-adc.ca/cdanet/office-number",
        label="CDA provider office number",
        identifier_type=IdentifierType.CDA_OFFICE,
        jurisdiction=Jurisdiction.CA,
        notes=(
            "Records where the service was provided, not who is paid. One dentist has "
            "N (UIN, office number) pairs."
        ),
    ),
    IdentifierNamespace(
        system="https://www.hcaiinfo.ca/facility-registry-number",
        label="HCAI facility registry number",
        identifier_type=IdentifierType.HCAI_FACILITY,
        jurisdiction=Jurisdiction.ON,
        notes="Required before applying for an FSRA service provider licence.",
    ),
    IdentifierNamespace(
        system="https://www.hcaiinfo.ca/provider",
        label="HCAI provider record",
        identifier_type=IdentifierType.HCAI_PROVIDER,
        jurisdiction=Jurisdiction.ON,
        notes=(
            "Facility-scoped: a clinician at three facilities has three HCAI provider "
            "records with no cross-facility identity. Name and profession are immutable "
            "once entered, so stale and pre-name-change values persist by design."
        ),
    ),
    IdentifierNamespace(
        system="https://www.fsrao.ca/service-provider-licence",
        label="FSRA service provider licence",
        identifier_type=IdentifierType.FSRA_SERVICE_PROVIDER_LICENCE,
        jurisdiction=Jurisdiction.ON,
        notes=(
            "Licenses the BUSINESS, not the clinician. Required at both service time "
            "and invoice time for an insurer to pay the facility directly."
        ),
    ),
    IdentifierNamespace(
        system="https://www.telus.com/health/eclaims/provider",
        label="TELUS Health eClaims provider ID",
        identifier_type=IdentifierType.BENEFITS_NETWORK_ID,
        jurisdiction=Jurisdiction.CA,
        notes=(
            "TELUS Health, a private intermediary, is the registrar for roughly 31 "
            "payers. Records fan out into insurer plan-member directories and 25+ "
            "practice-management vendors, each an independent copy."
        ),
    ),
)

IDENTIFIER_NAMESPACES_BY_SYSTEM: dict[str, IdentifierNamespace] = {
    ns.system: ns for ns in IDENTIFIER_NAMESPACES
}


# ---------------------------------------------------------------------------
# Lookups
# ---------------------------------------------------------------------------


def get_college(code: str) -> College | None:
    """Look up a college by its short code (case insensitive)."""
    if not code:
        return None
    return COLLEGES_BY_CODE.get(code.strip().upper())


def colleges_for(
    jurisdiction: Jurisdiction | None = None,
    profession: Profession | None = None,
) -> tuple[College, ...]:
    """Return colleges matching the given jurisdiction and/or profession."""
    result = []
    for college in COLLEGES:
        if jurisdiction is not None and jurisdiction not in college.jurisdictions:
            continue
        if profession is not None and profession not in college.professions:
            continue
        result.append(college)
    return tuple(result)


def resolve_naming_system(
    college_code: str | None,
    profession: Profession | None,
    jurisdiction: Jurisdiction | None,
    identifier_type: IdentifierType = IdentifierType.COLLEGE_LICENCE,
) -> str:
    """Resolve the identifier ``system`` URI for a licence number.

    Falls back to a deterministic synthetic namespace so that identifier equality
    can never be evaluated across two genuinely different namespaces, even when
    the source registry is unknown to the catalogue. This is the central fix for
    treating a bare licence number as a global key: a licence number without a
    namespace is not comparable.
    """
    if identifier_type is not IdentifierType.COLLEGE_LICENCE:
        return _fallback_system(identifier_type, jurisdiction, profession, college_code)

    college = get_college(college_code) if college_code else None
    if college is not None and profession is not None:
        explicit = college.naming_system_for(profession)
        if explicit:
            return explicit
    if college is not None and len(college.naming_systems) == 1:
        return next(iter(college.naming_systems.values()))

    if jurisdiction is not None and profession is not None:
        slug = f"ca-{jurisdiction.value.lower()}-license-{profession.value.replace('_', '-')}"
        return infoway_naming_system(slug)

    return _fallback_system(identifier_type, jurisdiction, profession, college_code)


def _fallback_system(
    identifier_type: IdentifierType,
    jurisdiction: Jurisdiction | None,
    profession: Profession | None,
    college_code: str | None,
) -> str:
    parts = [identifier_type.value]
    if college_code:
        parts.append(college_code.strip().upper())
    if jurisdiction is not None:
        parts.append(jurisdiction.value)
    if profession is not None:
        parts.append(profession.value)
    return "urn:provider-registry:namespace:" + ":".join(parts)


def licence_format_for(college_code: str | None, system: str | None = None) -> LicenceFormat:
    """Return the advisory licence format for a college code or identifier system."""
    college = get_college(college_code) if college_code else None
    if college is not None:
        return college.licence_format
    if system and system in IDENTIFIER_NAMESPACES_BY_SYSTEM:
        return IDENTIFIER_NAMESPACES_BY_SYSTEM[system].format
    return LicenceFormat()


__all__ = [
    "COLLEGES",
    "COLLEGES_BY_CODE",
    "IDENTIFIER_NAMESPACES",
    "IDENTIFIER_NAMESPACES_BY_SYSTEM",
    "INFOWAY_NAMING_SYSTEM_BASE",
    "MINC_SYSTEM",
    "College",
    "IdentifierNamespace",
    "LicenceFormat",
    "colleges_for",
    "get_college",
    "infoway_naming_system",
    "licence_format_for",
    "resolve_naming_system",
]
