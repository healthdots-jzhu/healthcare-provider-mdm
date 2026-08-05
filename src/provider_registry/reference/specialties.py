"""Specialty crosswalk.

There is no single Canadian practitioner-specialty code system. Two provincial
physician registers publish different vocabularies for the same concepts:

===============================  ==========================================
Concept                          Divergence between two live register feeds
===============================  ==========================================
Cardiovascular/thoracic surgery  ``Cardiovascular and Thoracic Surgery`` vs
                                 ``Cardio-Vascular and Thoracic Surgery``
Otolaryngology                   ``Otolaryngology - Head and Neck Surgery``
                                 vs ``Otolaryngology-Head and Neck Surgery``
Maternal-fetal medicine          ``Maternal Fetal Medicine`` vs
                                 ``Maternal-Fetal Medicine``
Reproductive endocrinology       ``...Endocrinology/Infertility`` vs
                                 ``...Endocrinology and Infertility``
Medical genetics                 ``Medical Genetics and Genomics`` vs
                                 ``Medical Genetics``
===============================  ==========================================

Fuzzy string similarity on the raw labels papers over this inconsistently: it
scores ``Cardiology`` against ``Cardiac Surgery`` highly (both share a stem)
while scoring the *same* specialty across two registers below 1.0. Mapping to a
canonical code first, and comparing codes, is both more accurate and auditable.

Two further facts drive the design:

* An **empty specialty is meaningful, not missing**. Physicians who trained
  before family-medicine certification became a registration requirement are
  deemed general practitioners, and their register profile shows ``none``. Do not
  impute a specialty from an empty value.
* Specialty is a **triple**, not a scalar: ``(specialty, certifying_body,
  effective_date)``. In Ontario alone three certifying bodies appear -- the Royal
  College of Physicians and Surgeons of Canada, the College of Family Physicians
  of Canada, and CPSO itself for recognised specialists.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from .vocabularies import _fold


class CertifyingBody(StrEnum):
    """Body that conferred a specialty designation."""

    RCPSC = "rcpsc"
    CFPC = "cfpc"
    COLLEGE_RECOGNIZED = "college_recognized"
    OTHER = "other"
    UNKNOWN = "unknown"


_CERTIFYING_BODY_ALIASES: dict[str, CertifyingBody] = {
    "royal college of physicians and surgeons of canada": CertifyingBody.RCPSC,
    "royal college": CertifyingBody.RCPSC,
    "rcpsc": CertifyingBody.RCPSC,
    "frcpc": CertifyingBody.RCPSC,
    "frcsc": CertifyingBody.RCPSC,
    "college of family physicians of canada": CertifyingBody.CFPC,
    "cfpc": CertifyingBody.CFPC,
    "ccfp": CertifyingBody.CFPC,
    "fcfp": CertifyingBody.CFPC,
    "cpso recognized specialist": CertifyingBody.COLLEGE_RECOGNIZED,
    "cpso recognised specialist": CertifyingBody.COLLEGE_RECOGNIZED,
    "recognized specialist": CertifyingBody.COLLEGE_RECOGNIZED,
    "college recognized": CertifyingBody.COLLEGE_RECOGNIZED,
}


def canonical_certifying_body(value: str | None) -> CertifyingBody:
    folded = _fold(value or "")
    if not folded:
        return CertifyingBody.UNKNOWN
    if folded in _CERTIFYING_BODY_ALIASES:
        return _CERTIFYING_BODY_ALIASES[folded]
    for alias, body in _CERTIFYING_BODY_ALIASES.items():
        if alias in folded:
            return body
    return CertifyingBody.OTHER


@dataclass(frozen=True, slots=True)
class Specialty:
    """A canonical specialty concept."""

    code: str
    display: str
    #: Parent specialty code when this concept is a subspecialty.
    parent: str | None = None
    #: True for training constructs and membership honours that registers
    #: nonetheless publish in a "specialty" field.
    is_training_construct: bool = False


#: ``code`` values are local to this platform. They are stable, lowercase,
#: underscore-delimited slugs; they are deliberately *not* presented as Infoway
#: ``PractitionerSpecialty`` codes because that value set's normative subset is
#: published behind Infoway's Terminology Gateway and is not reproduced here.
SPECIALTIES: tuple[Specialty, ...] = (
    Specialty("family_medicine", "Family Medicine"),
    Specialty("general_practice", "General Practice"),
    Specialty("emergency_medicine", "Emergency Medicine"),
    Specialty("internal_medicine", "Internal Medicine"),
    Specialty("general_internal_medicine", "General Internal Medicine", "internal_medicine"),
    Specialty("cardiology", "Cardiology", "internal_medicine"),
    Specialty("gastroenterology", "Gastroenterology", "internal_medicine"),
    Specialty("endocrinology_metabolism", "Endocrinology and Metabolism", "internal_medicine"),
    Specialty("nephrology", "Nephrology", "internal_medicine"),
    Specialty("respirology", "Respirology", "internal_medicine"),
    Specialty("rheumatology", "Rheumatology", "internal_medicine"),
    Specialty("infectious_diseases", "Infectious Diseases", "internal_medicine"),
    Specialty("hematology", "Hematology", "internal_medicine"),
    Specialty("medical_oncology", "Medical Oncology", "internal_medicine"),
    Specialty("geriatric_medicine", "Geriatric Medicine", "internal_medicine"),
    Specialty("critical_care_medicine", "Critical Care Medicine"),
    Specialty("clinical_immunology_allergy", "Clinical Immunology and Allergy"),
    Specialty("clinical_pharmacology_toxicology", "Clinical Pharmacology and Toxicology"),
    Specialty("occupational_medicine", "Occupational Medicine"),
    Specialty("addiction_medicine", "Addiction Medicine"),
    Specialty("pain_medicine", "Pain Medicine"),
    Specialty("palliative_medicine", "Palliative Medicine"),
    Specialty("sport_exercise_medicine", "Sport and Exercise Medicine"),
    Specialty("public_health_preventive_medicine", "Public Health and Preventive Medicine"),
    Specialty("community_medicine", "Community Medicine"),
    Specialty("anesthesiology", "Anesthesiology"),
    Specialty("dermatology", "Dermatology"),
    Specialty("neurology", "Neurology"),
    Specialty("psychiatry", "Psychiatry"),
    Specialty("child_adolescent_psychiatry", "Child and Adolescent Psychiatry", "psychiatry"),
    Specialty("geriatric_psychiatry", "Geriatric Psychiatry", "psychiatry"),
    Specialty("forensic_psychiatry", "Forensic Psychiatry", "psychiatry"),
    Specialty("neuropsychiatry", "Neuropsychiatry", "psychiatry"),
    Specialty("pediatrics", "Pediatrics"),
    Specialty("developmental_pediatrics", "Developmental Pediatrics", "pediatrics"),
    Specialty("neonatal_perinatal_medicine", "Neonatal-Perinatal Medicine", "pediatrics"),
    Specialty("pediatric_cardiology", "Pediatric Cardiology", "pediatrics"),
    Specialty("pediatric_critical_care_medicine", "Pediatric Critical Care Medicine", "pediatrics"),
    Specialty("pediatric_emergency_medicine", "Pediatric Emergency Medicine", "pediatrics"),
    Specialty("pediatric_endocrinology_metabolism", "Pediatric Endocrinology and Metabolism", "pediatrics"),
    Specialty("pediatric_gastroenterology", "Pediatric Gastroenterology", "pediatrics"),
    Specialty("pediatric_hematology_oncology", "Pediatric Hematology/Oncology", "pediatrics"),
    Specialty("pediatric_infectious_diseases", "Pediatric Infectious Diseases", "pediatrics"),
    Specialty("pediatric_nephrology", "Pediatric Nephrology", "pediatrics"),
    Specialty("pediatric_neurology", "Pediatric Neurology", "pediatrics"),
    Specialty("pediatric_respirology", "Pediatric Respirology", "pediatrics"),
    Specialty("pediatric_rheumatology", "Pediatric Rheumatology", "pediatrics"),
    Specialty("adolescent_medicine", "Adolescent Medicine", "pediatrics"),
    Specialty("obstetrics_gynecology", "Obstetrics and Gynecology"),
    Specialty("gynecologic_oncology", "Gynecologic Oncology", "obstetrics_gynecology"),
    Specialty(
        "gynecologic_reproductive_endocrinology_infertility",
        "Gynecologic Reproductive Endocrinology and Infertility",
        "obstetrics_gynecology",
    ),
    Specialty("maternal_fetal_medicine", "Maternal-Fetal Medicine", "obstetrics_gynecology"),
    Specialty("general_surgery", "General Surgery"),
    Specialty("general_surgical_oncology", "General Surgical Oncology", "general_surgery"),
    Specialty("colorectal_surgery", "Colorectal Surgery", "general_surgery"),
    Specialty("cardiac_surgery", "Cardiac Surgery"),
    Specialty("thoracic_surgery", "Thoracic Surgery"),
    Specialty("cardiovascular_thoracic_surgery", "Cardiovascular and Thoracic Surgery"),
    Specialty("vascular_surgery", "Vascular Surgery"),
    Specialty("neurosurgery", "Neurosurgery"),
    Specialty("orthopedic_surgery", "Orthopedic Surgery"),
    Specialty("plastic_surgery", "Plastic Surgery"),
    Specialty("pediatric_general_surgery", "Pediatric General Surgery", "general_surgery"),
    Specialty("pediatric_surgery", "Pediatric Surgery"),
    Specialty("urology", "Urology"),
    Specialty("otolaryngology_head_neck_surgery", "Otolaryngology - Head and Neck Surgery"),
    Specialty("ophthalmology", "Ophthalmology"),
    Specialty("physical_medicine_rehabilitation", "Physical Medicine and Rehabilitation"),
    Specialty("diagnostic_radiology", "Diagnostic Radiology"),
    Specialty("interventional_radiology", "Interventional Radiology", "diagnostic_radiology"),
    Specialty("neuroradiology", "Neuroradiology", "diagnostic_radiology"),
    Specialty("pediatric_radiology", "Pediatric Radiology", "diagnostic_radiology"),
    Specialty("radiation_oncology", "Radiation Oncology"),
    Specialty("nuclear_medicine", "Nuclear Medicine"),
    Specialty("anatomical_pathology", "Anatomical Pathology"),
    Specialty("general_pathology", "General Pathology"),
    Specialty("hematological_pathology", "Hematological Pathology"),
    Specialty("forensic_pathology", "Forensic Pathology"),
    Specialty("neuropathology", "Neuropathology"),
    Specialty("medical_microbiology", "Medical Microbiology"),
    Specialty("medical_biochemistry", "Medical Biochemistry"),
    Specialty("medical_genetics_genomics", "Medical Genetics and Genomics"),
    Specialty("laboratory_medicine", "Laboratory Medicine"),
    Specialty("clinical_pathology", "Clinical Pathology"),
    Specialty("electroencephalography", "Electroencephalography"),
    # Training constructs and membership honours that appear in specialty fields.
    Specialty("surgical_foundations", "Surgical Foundations", is_training_construct=True),
    Specialty(
        "clinician_investigator_program",
        "Clinician Investigator Program",
        is_training_construct=True,
    ),
    Specialty(
        "fcfp_family_medicine",
        "Fellowship of the College of Family Physicians",
        parent="family_medicine",
        is_training_construct=True,
    ),
    Specialty(
        "family_medicine_emergency_medicine",
        "Family Medicine (Emergency Medicine)",
        parent="family_medicine",
    ),
)

SPECIALTIES_BY_CODE: dict[str, Specialty] = {s.code: s for s in SPECIALTIES}

#: Extra label variants beyond the auto-derived folded display name.
_EXTRA_ALIASES: dict[str, str] = {
    # Family medicine and general practice.
    "fam medicine": "family_medicine",
    "fam med": "family_medicine",
    "family physician": "family_medicine",
    "family practice": "family_medicine",
    "medecine familiale": "family_medicine",
    "ccfp": "family_medicine",
    "fcfp family medicine": "fcfp_family_medicine",
    "gp": "general_practice",
    "general practitioner": "general_practice",
    "family medicine emergency medicine": "family_medicine_emergency_medicine",
    "ccfp em": "family_medicine_emergency_medicine",
    # Register-to-register divergences measured across two live feeds.
    "cardio vascular and thoracic surgery": "cardiovascular_thoracic_surgery",
    "cardiothoracic surgery": "cardiovascular_thoracic_surgery",
    "otolaryngology head and neck surgery": "otolaryngology_head_neck_surgery",
    "otolaryngology": "otolaryngology_head_neck_surgery",
    "ent": "otolaryngology_head_neck_surgery",
    "maternal fetal medicine": "maternal_fetal_medicine",
    "gynecologic reproductive endocrinology infertility": (
        "gynecologic_reproductive_endocrinology_infertility"
    ),
    "reproductive endocrinology and infertility": (
        "gynecologic_reproductive_endocrinology_infertility"
    ),
    "medical genetics": "medical_genetics_genomics",
    "public health": "public_health_preventive_medicine",
    "public health and preventive medicine": "public_health_preventive_medicine",
    "medical microbiology and infectious diseases": "medical_microbiology",
    "pediatric hematology oncology": "pediatric_hematology_oncology",
    "diagnostic and clinical pathology": "clinical_pathology",
    "diagnostic and molecular pathology": "anatomical_pathology",
    "diagnostic and therapeutic radiology": "diagnostic_radiology",
    "clinical immunology": "clinical_immunology_allergy",
    "clinical pharmacology": "clinical_pharmacology_toxicology",
    "endocrinology": "endocrinology_metabolism",
    # Common colloquial and abbreviated forms found in payer files.
    "obgyn": "obstetrics_gynecology",
    "ob gyn": "obstetrics_gynecology",
    "obs gyn": "obstetrics_gynecology",
    "orthopedics": "orthopedic_surgery",
    "orthopaedics": "orthopedic_surgery",
    "orthopaedic surgery": "orthopedic_surgery",
    "ortho": "orthopedic_surgery",
    "peds": "pediatrics",
    "paediatrics": "pediatrics",
    "paediatric": "pediatrics",
    "psych": "psychiatry",
    "anaesthesiology": "anesthesiology",
    "anesthesia": "anesthesiology",
    "anaesthesia": "anesthesiology",
    "physiatry": "physical_medicine_rehabilitation",
    "pmr": "physical_medicine_rehabilitation",
    "radiology": "diagnostic_radiology",
    "er": "emergency_medicine",
    "emerg": "emergency_medicine",
    "icu": "critical_care_medicine",
    "haematology": "hematology",
    "oncology": "medical_oncology",
    "neuro": "neurology",
    "derm": "dermatology",
    "gi": "gastroenterology",
    "id": "infectious_diseases",
}


def _build_alias_index() -> dict[str, str]:
    index: dict[str, str] = {}
    for specialty in SPECIALTIES:
        index[_fold(specialty.display)] = specialty.code
        index[_fold(specialty.code.replace("_", " "))] = specialty.code
    # Explicit aliases win over auto-derived ones.
    index.update(_EXTRA_ALIASES)
    return index


_ALIAS_INDEX: dict[str, str] = _build_alias_index()

#: Separators observed in multi-valued specialty fields. Pipe-delimited is the
#: dominant convention (e.g. ``"Child and Adolescent Psychiatry | Psychiatry"``),
#: but semicolons and commas also appear.
_SPLIT_RE = re.compile(r"\s*[|;/]\s*|\s*,\s*(?![^(]*\))")


def split_specialty_field(raw: str | None) -> list[str]:
    """Split a multi-valued specialty field into trimmed individual labels.

    Values carry trailing whitespace in live feeds (e.g. ``"Family Medicine "``),
    so each part is stripped. An empty field yields an empty list, which callers
    must interpret as "no specialty designation" rather than "unknown".
    """
    if not raw or not raw.strip():
        return []
    parts = [part.strip() for part in _SPLIT_RE.split(raw)]
    return [part for part in parts if part]


def canonical_specialty(label: str | None) -> str | None:
    """Map one specialty label onto a canonical code, or ``None`` if unmappable."""
    folded = _fold(label or "")
    if not folded:
        return None
    if folded in _ALIAS_INDEX:
        return _ALIAS_INDEX[folded]

    # Strip trailing qualifiers such as "(Adult)" or a certification suffix.
    simplified = re.sub(r"\b(adult|paediatric|pediatric)\b$", "", folded).strip()
    if simplified and simplified in _ALIAS_INDEX:
        return _ALIAS_INDEX[simplified]

    # Longest-alias containment as a last resort, so that
    # "Consultant in Diagnostic Radiology" still resolves.
    best: str | None = None
    best_len = 0
    for alias, code in _ALIAS_INDEX.items():
        if len(alias) > 4 and alias in folded and len(alias) > best_len:
            best, best_len = code, len(alias)
    return best


def canonical_specialties(raw: str | None) -> list[str]:
    """Split and canonicalise a multi-valued specialty field, preserving order."""
    codes: list[str] = []
    for label in split_specialty_field(raw):
        code = canonical_specialty(label)
        if code and code not in codes:
            codes.append(code)
    return codes


def specialty_display(code: str | None) -> str | None:
    specialty = SPECIALTIES_BY_CODE.get(code or "")
    return specialty.display if specialty else None


def are_related(code_a: str | None, code_b: str | None) -> bool:
    """True when two specialty codes are the same concept or parent/child.

    Used so that a record listing ``Internal Medicine`` and one listing
    ``Cardiology`` are treated as compatible rather than conflicting: registers
    frequently publish a subspecialty alongside its parent, and payer files often
    carry only the parent.
    """
    if not code_a or not code_b:
        return False
    if code_a == code_b:
        return True
    a = SPECIALTIES_BY_CODE.get(code_a)
    b = SPECIALTIES_BY_CODE.get(code_b)
    if a is None or b is None:
        return False
    return a.parent == code_b or b.parent == code_a or (
        a.parent is not None and a.parent == b.parent
    )


__all__ = [
    "SPECIALTIES",
    "SPECIALTIES_BY_CODE",
    "CertifyingBody",
    "Specialty",
    "are_related",
    "canonical_certifying_body",
    "canonical_specialties",
    "canonical_specialty",
    "specialty_display",
    "split_specialty_field",
]
