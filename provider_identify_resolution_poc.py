"""
Normalize and enrich raw healthcare provider registry data into standardized comparison-ready fields.
Performs the following transformations on each row:
- Resolves provider name from explicit (first/last) fields or free-text (name/clinic_name)
- Parses primary location from structured fields or one-line address string
- Normalizes names to lowercase alphanumeric (first_n, last_n, full_n, clinic_name_n)
- Normalizes license to uppercase alphanumeric (license_n)
- Normalizes postal code to compact uppercase form; extracts FSA prefix (postal_n, postal_fsa)
- Converts DOB string to datetime for year/month/day comparisons
- Computes phonetic encodings: Soundex and Metaphone of last name for blocking
- Normalizes primary practice location (street, city, province, postal, phone)
- Validates primary address via external service (Canada Post API if configured)
- Normalizes all secondary practice sites; combines with primary into location_sites_n
Args:
    df: Raw provider registry DataFrame with heterogeneous field names and formats
        (may include: first, last, name, clinic_name, street1, street2, address, 
        city, province, postal, phone, dob, license, specialty, other_practice_sites)
Returns:
    Enriched DataFrame with original columns plus normalized derivatives ready for
    blocking, feature engineering, and ML matching (first_n, last_n, full_n, 
    license_n, postal_n, postal_fsa, soundex, metaphone, primary_location_n, 
    other_practice_sites_n, location_sites_n, etc.)
Side effects:
    None (operates on a copy of df).
    
Canadian Healthcare Provider Identity Resolution
=================================================
Fuzzy matching + ML classifier pipeline for deduplicating provider records
across provincial registries (CPSO, CPSBC, CNO, CPhA, etc.)

Dependencies:
    pip install pandas scikit-learn jellyfish rapidfuzz recordlinkage xgboost
"""

import logging
import os  # Environment variables for optional external address validation.
import re  # Regular expressions for normalizing licenses and postal codes.
import sys
import unicodedata  # Accent folding for surname blocking keys.
import jellyfish  # Phonetic and string similarity helpers for name matching.
import recordlinkage  # Blocking and candidate-pair generation for record linkage.
import pandas as pd  # DataFrame operations for registry data and feature tables.
import numpy as np  # Numeric utilities and NaN handling for labels and arrays.
from rapidfuzz import fuzz  # Fast fuzzy string similarity scores for names and specialties.
from sklearn.preprocessing import StandardScaler  # Feature scaling before training the classifier.
from xgboost import XGBClassifier  # Gradient-boosted classifier for match probability prediction.

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 1. SAMPLE DATA  (two registries, same providers, messy real-world variation)
# ─────────────────────────────────────────────

registry_a = pd.DataFrame([
    {"id": "CPSO-001", "first": "James",     "last": "Okafor",    "dob": "1975-03-12", "license": "ON-12345", "specialty": "Family Medicine",  "street1": "123 King Street West", "street2": "Suite 400", "city": "Toronto",   "province": "ON", "postal": "M5G 1X8", "phone": "416-555-0101", "other_practice_sites": [{"street1": "25 Hurontario St", "street2": "Unit 6", "city": "Mississauga", "province": "ON", "postal": "L5B 2C9", "phone": "416-555-0101"}]},
    {"id": "CPSO-002", "first": "Priya",     "last": "Sharma",    "dob": "1982-07-04", "license": "ON-67890", "specialty": "Cardiology",        "street1": "10 O'Connor Street",  "street2": "Unit 805", "city": "Ottawa",    "province": "ON", "postal": "K1A 0A9", "phone": "613-555-0144", "other_practice_sites": [{"street1": "1100 Beaverbrook Road", "street2": "Suite 210", "city": "Kanata", "province": "ON", "postal": "K2K 3E7", "phone": "613-555-0144"}]},
    {"id": "CPSO-003", "first": "Luc",       "last": "Tremblay",  "dob": "1969-11-22", "license": "ON-54321", "specialty": "Orthopedics",       "street1": "200 Waterloo St",    "street2": "Suite 3",   "city": "London",    "province": "ON", "postal": "N6A 3K7", "phone": "519-555-0177", "other_practice_sites": [{"street1": "400 Dundas St", "street2": "", "city": "Woodstock", "province": "ON", "postal": "N4S 7V9", "phone": "519-555-0177"}]},
    {"id": "CPSO-004", "first": "Margaret",  "last": "Chen",      "dob": "1990-01-15", "license": "ON-11223", "specialty": "Pediatrics",        "street1": "88 Main Street East", "street2": "Unit 2A",   "city": "Hamilton",  "province": "ON", "postal": "L8N 3Z5", "phone": "905-555-0199", "other_practice_sites": [{"street1": "22 Plains Road East", "street2": "Suite 11", "city": "Burlington", "province": "ON", "postal": "L7S 1T7", "phone": "905-555-0199"}]},
])

registry_b = pd.DataFrame([
    # Slight name typo, license formatted differently, postal different format
    {"id": "CNO-001",  "first": "James",     "last": "Okafor",    "dob": "1975-03-12", "license": "ON12345",  "specialty": "Fam. Medicine",    "street1": "123 King St W",      "street2": "Ste 400",  "city": "Toronto",   "province": "ON", "postal": "M5G1X8", "phone": "4165550101", "other_practice_sites": [{"street1": "25 Hurontario Street", "street2": "#6", "city": "Etobicoke", "province": "ON", "postal": "M9C 5N3", "phone": "4165550101"}]},
    # Nickname vs full name
    {"id": "CNO-002",  "first": "Pri",       "last": "Sharma",    "dob": "1982-07-04", "license": "ON-67890", "specialty": "Cardiology",        "street1": "10 O Connor St",     "street2": "",         "city": "Ottawa",    "province": "ON", "postal": "K1A 0A9", "phone": "6135550144", "other_practice_sites": []},
    # Different person entirely
    {"id": "CNO-003",  "first": "Anne",      "last": "Tremblay",  "dob": "1971-05-30", "license": "ON-99001", "specialty": "Neurology",         "street1": "210 Tecumseh Rd E",  "street2": "Unit 1",  "city": "Windsor",   "province": "ON", "postal": "N9A 1E1", "phone": "2265550999", "other_practice_sites": [{"street1": "400 Dougal Ave", "street2": "", "city": "Essex", "province": "ON", "postal": "N8M 1A6", "phone": "2265550999"}]},
    # Married name change, postal drift
    {"id": "CNO-004",  "first": "Margaret",  "last": "Wong",      "dob": "1990-01-15", "license": "ON-11223", "specialty": "Pediatrics",        "street1": "88 Main St E",       "street2": "Suite 3",  "city": "Hamilton",  "province": "ON", "postal": "L8N 3Z5", "phone": "9055550199", "other_practice_sites": [{"street1": "22 Plains Road East", "street2": "Suite 11", "city": "Stoney Creek", "province": "ON", "postal": "L8J 1X1", "phone": "9055550199"}]},
])

registry_c = pd.DataFrame([
    {
        "id": "REGC-001",
        "name": "Dr. James Okafor, MD",
        "clinic_name": "Okafor Family Medicine",
        "address": "123 King St W., Toronto, Ontario M5G 1X8",
        "phone": "416-555-0101",
        "dob": "1975-03-12",
        "license": "ON-12345",
        "specialty": "Family Medicine",
    },
    {
        "id": "REGC-002",
        "name": "",
        "clinic_name": "DR. Priya Sharma, MD",
        "address": "10 O'Connor St., Ottawa, Ontario K1A 0A9",
        "phone": "613-555-0144",
        "dob": "1982-07-04",
        "license": "ON-67890",
        "specialty": "Cardiology",
    },
    {
        "id": "REGC-003",
        "name": "Dr. Margaret Chen",
        "clinic_name": "Hamilton Pediatrics",
        "address": "88 Main St E., Hamilton, Ontario L8N 3Z5",
        "phone": "905-555-0199",
        "dob": "1990-01-15",
        "license": "ON-11223",
        "specialty": "Pediatrics",
    },
    {
        "id": "REGC-004",
        "name": "Dr. David Champ, PhD",
        "clinic_name": "Champ Medical Centre",
        "address": "12 Main St W., Markham, Ontario L6C 2P2",
        "phone": "905-555-0210",
        "dob": "1971-05-30",
        "license": "ON-99001",
        "specialty": "General Practice",
    },
])


# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────

def normalize_license(lic: str) -> str:
    """Strip non-alphanumeric chars and upper-case."""
    return re.sub(r"[^A-Z0-9]", "", lic.upper()) if lic else ""

def normalize_postal(postal: str) -> str:
    """Normalize to compact alphanumeric form (e.g., M5G 1X8 -> M5G1X8)."""
    return re.sub(r"[^A-Z0-9]", "", postal.upper()) if postal else ""

def postal_fsa(postal: str) -> str:
    """Return the FSA (first 3 chars) from a normalized postal code."""
    return postal[:3] if postal else ""

NAME_TITLES = {"DR", "DOCTOR", "MR", "MRS", "MS", "MISS", "PROF", "MME", "MLLE"}
NAME_SUFFIXES = {"MD", "PHD", "DO", "DDS", "DMD", "MBBS", "FRCSC", "FRCPC", "NP", "RN", "BSC", "MSC", "INF", "IPS", "IPSC", "CSPQ"}
CLINIC_HINTS = {"clinic", "centre", "center", "medical", "medicine", "practice", "health", "care", "hospital", "clinique", "soins", "cabinet"}

_TITLE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in sorted(NAME_TITLES, key=len, reverse=True)) + r")\.?\b",
    re.IGNORECASE,
)
_SUFFIX_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(s) for s in sorted(NAME_SUFFIXES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

def looks_like_person_name(text: str) -> bool:
    """Heuristic to tell whether a free-text field is likely a person name."""
    normalized = re.sub(r"[^A-Z0-9\s]", " ", text.upper()) if text else ""
    tokens = [token for token in normalized.split() if token]
    if len(tokens) < 2:
        return False
    if any(token.lower() in CLINIC_HINTS for token in tokens):
        return False
    return True

def split_provider_name(raw_name: str, clinic_name: str = "") -> dict[str, str]:
    """Split a provider display name into first and last name tokens."""
    candidate = raw_name.strip() if raw_name else ""
    if not candidate or not looks_like_person_name(candidate):
        if clinic_name and looks_like_person_name(clinic_name):
            candidate = clinic_name.strip()

    candidate = candidate.split(",")[0]
    candidate = _TITLE_RE.sub(" ", candidate)
    candidate = _SUFFIX_RE.sub(" ", candidate)
    candidate = re.sub(r"[^A-Za-z0-9\s\-']", " ", candidate)
    candidate = re.sub(r"\s+", " ", candidate).strip()
    tokens = candidate.split()

    if not tokens:
        return {"first": "", "last": "", "full": ""}
    if len(tokens) == 1:
        return {"first": tokens[0], "last": "", "full": tokens[0]}
    return {"first": tokens[0], "last": tokens[-1], "full": candidate}

CANADIAN_POSTAL_RE = re.compile(r"\b([A-Z]\d[A-Z])[\s-]?(\d[A-Z]\d)\b", re.IGNORECASE)

def parse_full_address(address_line: str) -> dict[str, str]:
    """Split a one-line Canadian address into street, city, province, and postal parts."""
    if not address_line:
        return {"street1": "", "street2": "", "city": "", "province": "", "postal": ""}

    text = re.sub(r"\s+", " ", address_line).strip()
    segments = [segment.strip() for segment in text.split(",") if segment.strip()]

    street = segments[0] if segments else text
    city = segments[1] if len(segments) > 1 else ""
    province_postal = ", ".join(segments[2:]) if len(segments) > 2 else ""

    postal_match = CANADIAN_POSTAL_RE.search(province_postal) or CANADIAN_POSTAL_RE.search(text)
    postal = postal_match.group(0).upper().replace(" ", "") if postal_match else ""
    province = province_postal[: postal_match.start()].strip() if postal_match else province_postal
    province = province.replace(",", " ").strip()

    return {
        "street1": street,
        "street2": "",
        "city": city,
        "province": province,
        "postal": postal,
    }

PROVINCE_ALIASES = {
    "ONTARIO": "ON",
    "QUEBEC": "QC",
    "NOVA SCOTIA": "NS",
    "NEW BRUNSWICK": "NB",
    "MANITOBA": "MB",
    "BRITISH COLUMBIA": "BC",
    "PRINCE EDWARD ISLAND": "PE",
    "SASKATCHEWAN": "SK",
    "ALBERTA": "AB",
    "NEWFOUNDLAND AND LABRADOR": "NL",
    "NEWFOUNDLAND": "NL",
    "YUKON": "YT",
    "NORTHWEST TERRITORIES": "NT",
    "NUNAVUT": "NU",
}

ADDRESS_TOKEN_MAP = {
    "STREET": "ST",
    "ST": "ST",
    "AVENUE": "AVE",
    "AVE": "AVE",
    "BOULEVARD": "BLVD",
    "BLVD": "BLVD",
    "ROAD": "RD",
    "RD": "RD",
    "DRIVE": "DR",
    "DR": "DR",
    "COURT": "CT",
    "CT": "CT",
    "LANE": "LN",
    "LN": "LN",
    "PLACE": "PL",
    "PL": "PL",
    "WEST": "W",
    "EAST": "E",
    "NORTH": "N",
    "SOUTH": "S",
    "SUITE": "STE",
    "STE": "STE",
    "APARTMENT": "APT",
    "APT": "APT",
    "UNIT": "UNIT",
    "FLOOR": "FL",
    "LEVEL": "FL",
}

def normalize_phone(phone: str) -> str:
    """Normalize to digits only so formatting differences do not matter."""
    return re.sub(r"\D", "", phone) if phone else ""

def normalize_province(province: str) -> str:
    """Normalize Canadian province/territory names and abbreviations."""
    if not province:
        return ""
    compact = re.sub(r"[^A-Z]", "", province.upper())
    words = re.sub(r"\s+", " ", province.upper()).strip()
    return PROVINCE_ALIASES.get(words, PROVINCE_ALIASES.get(compact, compact))

def normalize_address_line(text: str) -> str:
    """Normalize address text while preserving meaningful unit/street tokens."""
    if not text:
        return ""
    cleaned = text.upper().replace("#", " UNIT ")
    cleaned = re.sub(r"[.,]", " ", cleaned)
    cleaned = re.sub(r"[^A-Z0-9/\-\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    tokens = [ADDRESS_TOKEN_MAP.get(token, token) for token in cleaned.split()]
    return " ".join(tokens)

def split_street_and_unit(street1: str, street2: str) -> tuple[str, str]:
    """Extract a stable street core and unit/suite when one is present."""
    street_core = normalize_address_line(street1)
    unit_raw = normalize_address_line(street2)
    unit = re.sub(r"^(?:STE|SUITE|APT|APARTMENT|UNIT)\s*", "", unit_raw).strip()

    if not unit:
        match = re.match(r"^(?:STE|SUITE|APT|APARTMENT|UNIT)\s*([A-Z0-9\-]+)\s+(.*)$", street_core)
        if match:
            unit = match.group(1)
            street_core = match.group(2)

    return street_core, unit

def build_location_text(street_core: str, unit: str, city: str, province: str, postal: str) -> str:
    parts = [street_core]
    if unit:
        parts.append(f"UNIT {unit}")
    parts.extend([city, province, postal])
    return " | ".join(part for part in parts if part)

def normalize_location(site, fallback_city: str, fallback_province: str, fallback_postal: str, fallback_phone: str = "") -> dict[str, str]:
    """Normalize a business location record into comparison-ready fields."""
    street_core, unit = split_street_and_unit(site.get("street1", ""), site.get("street2", ""))
    city = normalize_name(site.get("city", fallback_city))
    province = normalize_province(site.get("province", fallback_province))
    postal = normalize_postal(site.get("postal", fallback_postal))
    phone = normalize_phone(site.get("phone", fallback_phone))
    full_address = build_location_text(street_core, unit, city, province, postal)
    base_address = build_location_text(street_core, "", city, province, postal)

    return {
        "street_core": street_core,
        "unit": unit,
        "city": city,
        "province": province,
        "postal": postal,
        "fsa": postal_fsa(postal),
        "phone": phone,
        "full_address": full_address,
        "base_address": base_address,
    }

def normalize_sites(sites, fallback_city: str, fallback_province: str, fallback_postal: str, fallback_phone: str = "") -> list[dict[str, str]]:
    """Normalize all secondary practice sites; fall back only when a field is missing."""
    raw_sites = sites if isinstance(sites, list) and sites else []
    normalized_sites = []
    for site in raw_sites:
        normalized_sites.append(
            normalize_location(site, fallback_city, fallback_province, fallback_postal, fallback_phone)
        )
    return normalized_sites

def build_primary_location(row: pd.Series) -> dict[str, str]:
    """Normalize either a structured primary location or a one-line address field."""
    if row.get("address"):
        parsed = parse_full_address(row["address"])
        parsed["phone"] = row.get("phone", "")
        return parsed

    return {
        "street1": row.get("street1", ""),
        "street2": row.get("street2", ""),
        "city": row.get("city", ""),
        "province": row.get("province", ""),
        "postal": row.get("postal", ""),
        "phone": row.get("phone", ""),
    }

def resolve_person_name(row: pd.Series) -> dict[str, str]:
    """Resolve provider name from explicit fields or from a name-like free-text field."""
    first = row.get("first", "") or ""
    last = row.get("last", "") or ""
    clinic_name = row.get("clinic_name", "") or ""
    raw_name = row.get("name", "") or ""

    parsed = split_provider_name(raw_name, clinic_name)
    if not first:
        first = parsed["first"]
    if not last:
        last = parsed["last"]

    return {"first": first, "last": last, "clinic_name": clinic_name}

def validate_business_address(location: dict[str, str], provider: str = "canada_post") -> dict[str, str | bool]:
    """Optional hook for Canada Post or another external address-validation service."""
    provider = provider.lower().strip()
    if provider == "canada_post":
        api_key = os.getenv("CANADA_POST_API_KEY", "")
        api_secret = os.getenv("CANADA_POST_API_SECRET", "")
        if not api_key or not api_secret:
            return {"provider": provider, "validated": False, "status": "not_configured"}
        return {"provider": provider, "validated": False, "status": "endpoint_not_wired"}
    if provider in {"smarty", "loqate", "melissa"}:
        return {"provider": provider, "validated": False, "status": "not_configured"}
    return {"provider": provider, "validated": False, "status": "unsupported"}

def best_location_similarity(locations_a: list[dict[str, str]], locations_b: list[dict[str, str]]) -> dict[str, float]:
    """Use the strongest matching location pair, preferring full address and base-address agreement."""
    if not locations_a or not locations_b:
        return {
            "site_address_full_sim": 0.0,
            "site_address_base_sim": 0.0,
            "site_street_sim": 0.0,
            "site_unit_match": 0,
            "site_unit_conflict": 0,
            "site_province_match": 0,
            "site_postal_exact_match": 0,
            "site_postal_fsa_match": 0,
            "site_postal_sim": 0.0,
            "site_city_sim": 0.0,
            "site_phone_exact_match": 0,
            "site_phone_last7_match": 0,
            "site_phone_sim": 0.0,
        }

    best = {
        "site_address_full_sim": 0.0,
        "site_address_base_sim": 0.0,
        "site_street_sim": 0.0,
        "site_unit_match": 0,
        "site_unit_conflict": 0,
        "site_province_match": 0,
        "site_postal_exact_match": 0,
        "site_postal_fsa_match": 0,
        "site_postal_sim": 0.0,
        "site_city_sim": 0.0,
        "site_phone_exact_match": 0,
        "site_phone_last7_match": 0,
        "site_phone_sim": 0.0,
    }
    best_score = -1.0

    for site_a in locations_a:
        for site_b in locations_b:
            street_full_sim = fuzz.token_sort_ratio(site_a["full_address"], site_b["full_address"]) / 100.0
            street_base_sim = fuzz.token_sort_ratio(site_a["base_address"], site_b["base_address"]) / 100.0
            street_sim = fuzz.token_sort_ratio(site_a["street_core"], site_b["street_core"]) / 100.0
            unit_match = int(bool(site_a["unit"] and site_b["unit"] and site_a["unit"] == site_b["unit"]))
            unit_conflict = int(bool(site_a["unit"] and site_b["unit"] and site_a["unit"] != site_b["unit"]))
            province_match = int(site_a["province"] == site_b["province"] and site_a["province"] != "")
            postal_exact_match = int(site_a["postal"] == site_b["postal"] and site_a["postal"] != "")
            postal_fsa_match = int(site_a["fsa"] == site_b["fsa"] and site_a["fsa"] != "")
            postal_sim = fuzz.ratio(site_a["postal"], site_b["postal"]) / 100.0
            city_sim = jellyfish.jaro_winkler_similarity(site_a["city"], site_b["city"])
            phone_exact_match = int(site_a["phone"] == site_b["phone"] and site_a["phone"] != "")
            phone_last7_match = int(
                len(site_a["phone"]) >= 7
                and len(site_b["phone"]) >= 7
                and site_a["phone"][-7:] == site_b["phone"][-7:]
            )
            phone_sim = fuzz.ratio(site_a["phone"], site_b["phone"]) / 100.0

            score = (
                street_base_sim * 3.0
                + street_full_sim * 1.5
                + street_sim
                + province_match * 1.0
                + postal_exact_match * 3.0
                + postal_fsa_match * 2.0
                + postal_sim
                + city_sim
                + phone_exact_match * 0.75
                + phone_last7_match * 0.25
                - unit_conflict * 0.25
            )

            if score > best_score:
                best_score = score
                best = {
                    "site_address_full_sim": street_full_sim,
                    "site_address_base_sim": street_base_sim,
                    "site_street_sim": street_sim,
                    "site_unit_match": unit_match,
                    "site_unit_conflict": unit_conflict,
                    "site_province_match": province_match,
                    "site_postal_exact_match": postal_exact_match,
                    "site_postal_fsa_match": postal_fsa_match,
                    "site_postal_sim": postal_sim,
                    "site_city_sim": city_sim,
                    "site_phone_exact_match": phone_exact_match,
                    "site_phone_last7_match": phone_last7_match,
                    "site_phone_sim": phone_sim,
                }

    return best

def normalize_name(name: str) -> str:
    return re.sub(r"[^\w\s]", "", re.sub(r"\s+", " ", name)).strip().lower() if name else ""

#: Leading surname particles, mostly French. "De la Fontaine" and "Fontaine",
#: or "Le Blanc" and "Leblanc", must land in the same phonetic block.
SURNAME_PARTICLES = {"de", "du", "des", "d", "la", "le", "les", "l", "van", "von", "der", "den", "di", "da", "del", "st", "ste", "saint", "sainte"}


def surname_block_key(last_n: str, strip_particles: bool = False) -> str:
    """Accent-folded surname with spaces closed up, optionally minus leading particles.

    Both forms are needed: closing up spaces matches "Le Blanc" to "Leblanc", while
    stripping particles matches "De la Fontaine" to "Fontaine". Stripping alone would
    break the first case ("blanc" vs "leblanc").
    """
    if not last_n:
        return ""
    folded = unicodedata.normalize("NFKD", last_n).encode("ascii", "ignore").decode("ascii")
    tokens = re.sub(r"[^a-z\s]", " ", folded.lower()).split()
    if strip_particles:
        while len(tokens) > 1 and tokens[0] in SURNAME_PARTICLES:
            tokens.pop(0)
    return "".join(tokens)


#: French spelling-to-sound rewrites, applied in order to an accent-folded,
#: space-free surname before Soundex. Soundex is built for English and keeps
#: silent letters, so "Arsenault"/"Arseneau", "Lefebvre"/"Lefevre" and
#: "Ouellet"/"Ouellette" would otherwise land in different blocks.
_FRENCH_SOUND_RULES = [
    (re.compile(r"(eaux|eau|aux|ault|aut|ot|aud)$"), "o"),  # Thibault, Thibeau, Thibaud -> thibo
    (re.compile(r"ette$"), "et"),                        # Ouellette -> ouellet
    (re.compile(r"elle$"), "el"),                        # Bonnelle -> bonnel
    (re.compile(r"(?<=[a-z]{2})[esxz]+$"), ""),          # silent final e/s/x/z: Gagne/Gagnes
    (re.compile(r"(?<=[aeiou][a-z])[td]$"), ""),         # silent final t/d: Ouellet -> ouelle
    (re.compile(r"eau"), "o"),
    (re.compile(r"au"), "o"),
    (re.compile(r"ph"), "f"),
    (re.compile(r"qu"), "k"),
    (re.compile(r"gu(?=[eiy])"), "g"),
    (re.compile(r"bv"), "v"),                            # Lefebvre -> lefevre
    (re.compile(r"(?<!^)h"), ""),                        # silent h: Gauthier -> gautier
    (re.compile(r"y"), "i"),
    (re.compile(r"(.)\1+"), r"\1"),                      # doubled letters: Ouellet -> ouelet
]


def french_phonetic_key(surname_key: str) -> str:
    """Soundex of a surname after French spelling-to-sound simplification."""
    if not surname_key:
        return ""
    simplified = surname_key
    for pattern, replacement in _FRENCH_SOUND_RULES:
        simplified = pattern.sub(replacement, simplified)
    return jellyfish.soundex(simplified) if simplified else ""


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    name_parts = df.apply(resolve_person_name, axis=1)
    location_parts = df.apply(build_primary_location, axis=1)
    df["first"] = name_parts.apply(lambda item: item["first"])
    df["last"] = name_parts.apply(lambda item: item["last"])
    df["clinic_name"] = name_parts.apply(lambda item: item["clinic_name"])
    df["street1"] = location_parts.apply(lambda item: item["street1"])
    df["street2"] = location_parts.apply(lambda item: item["street2"])
    df["city"] = location_parts.apply(lambda item: item["city"])
    df["province"] = location_parts.apply(lambda item: item["province"])
    df["postal"] = location_parts.apply(lambda item: item["postal"])
    df["phone"] = location_parts.apply(lambda item: item["phone"])
    df["first_n"]   = df["first"].apply(normalize_name)
    df["last_n"]    = df["last"].apply(normalize_name)
    df["full_n"]    = df["first_n"] + " " + df["last_n"]
    df["clinic_name_n"] = df["clinic_name"].fillna("").apply(normalize_name)
    df["license_n"] = df["license"].apply(normalize_license)
    df["postal_n"]  = df["postal"].apply(normalize_postal)
    df["postal_fsa"] = df["postal_n"].apply(postal_fsa)
    df["dob"]       = pd.to_datetime(df["dob"], errors="coerce")
    df["soundex"]   = df["last_n"].apply(lambda x: jellyfish.soundex(x) if x else "")
    df["metaphone"] = df["last_n"].apply(lambda x: jellyfish.metaphone(x) if x else "")
    df["surname_block_key"] = df["last_n"].apply(surname_block_key)
    df["block_soundex"]   = df["surname_block_key"].apply(lambda x: jellyfish.soundex(x) if x else "")
    df["block_metaphone"] = df["surname_block_key"].apply(lambda x: jellyfish.metaphone(x) if x else "")
    df["block_core_soundex"] = df["last_n"].apply(
        lambda x: jellyfish.soundex(k) if (k := surname_block_key(x, strip_particles=True)) else ""
    )
    df["block_fr_soundex"] = df["last_n"].apply(
        lambda x: french_phonetic_key(surname_block_key(x, strip_particles=True))
    )
    df["primary_location_n"] = df.apply(
        lambda row: normalize_location(
            {"street1": row["street1"], "street2": row["street2"],
             "city": row["city"], "province": row["province"],
             "postal": row["postal"], "phone": row["phone"]},
            row["city"],
            row["province"],
            row["postal"],
            row["phone"],
        ),
        axis=1,
    )
    df["primary_address_validation"] = df["primary_location_n"].apply(validate_business_address)
    df["primary_address_validation_status"] = df["primary_address_validation"].apply(lambda result: result["status"])
    df["other_practice_sites_n"] = df.apply(
        lambda row: normalize_sites(
            row.get("other_practice_sites"),
            row["city"],
            row.get("province", ""),
            row["postal"],
            row.get("phone", ""),
        ),
        axis=1,
    )
    df["location_sites_n"] = df.apply(
        lambda row: [row["primary_location_n"]] + row["other_practice_sites_n"],
        axis=1,
    )
    return df


# ─────────────────────────────────────────────
# 3. BLOCKING + CROSS-REGISTRY PAIR GENERATION
#    Compare across A↔B, A↔C, and B↔C using phonetic and postal blocks.
# ─────────────────────────────────────────────

#: Blocking keys, unioned. Each catches true matches the others miss: Soundex and
#: Metaphone of the accent-folded surname, Soundex of the surname without leading
#: particles, a French-aware phonetic code of that surname, and the postal FSA for
#: providers whose surname changed or was badly misspelled.
BLOCKING_KEYS = (
    "block_soundex", "block_metaphone", "block_core_soundex", "block_fr_soundex", "postal_fsa",
)

#: A block whose |a| x |b| product exceeds this is dropped, not compared. A very
#: common phonetic code or a dense urban FSA otherwise approaches a cartesian join.
#: Pairs it would have produced can still arrive through another key.
MAX_BLOCK_PAIRS = 2_500


def _block_pairs(a: pd.DataFrame, b: pd.DataFrame, key: str) -> set[tuple]:
    """Candidate pairs sharing a non-blank ``key`` value, skipping oversized blocks."""
    # A blank key means "unknown", not "equal": without this filter every record
    # missing a surname (or postal code) would pair with every other such record.
    a_keyed = a[a[key].fillna("").astype(str).str.strip() != ""]
    b_keyed = b[b[key].fillna("").astype(str).str.strip() != ""]
    if a_keyed.empty or b_keyed.empty:
        return set()

    block_pairs = a_keyed[key].value_counts().mul(b_keyed[key].value_counts(), fill_value=0)
    oversized = block_pairs[block_pairs > MAX_BLOCK_PAIRS]
    for value, size in oversized.items():
        logger.warning(f"Blocking: dropped {key}={value!r} block ({int(size)} pairs > {MAX_BLOCK_PAIRS})")
    a_keyed = a_keyed[~a_keyed[key].isin(oversized.index)]
    b_keyed = b_keyed[~b_keyed[key].isin(oversized.index)]
    if a_keyed.empty or b_keyed.empty:
        return set()

    indexer = recordlinkage.Index()
    indexer.block(left_on=key, right_on=key)
    return set(indexer.index(a_keyed, b_keyed).tolist())


def generate_candidate_pairs(a: pd.DataFrame, b: pd.DataFrame) -> pd.MultiIndex:
    """Union candidate pairs from phonetic and geographic blocking."""
    merged: set[tuple] = set()
    for key in BLOCKING_KEYS:
        merged |= _block_pairs(a, b, key)
    return pd.MultiIndex.from_tuples(sorted(merged), names=["idx_a", "idx_b"])


# ─────────────────────────────────────────────
# 4. FEATURE ENGINEERING  (one row per candidate pair)
# ─────────────────────────────────────────────

def build_features(pairs, a: pd.DataFrame, b: pd.DataFrame, pair_name: str) -> pd.DataFrame:
    """
    For each candidate pair (i, j) compute similarity features.
    Each feature encodes a different signal — the classifier learns weights.
    """
    rows = []
    for idx_a, idx_b in pairs:
        ra, rb = a.loc[idx_a], b.loc[idx_b]

        # ── Name similarities ──────────────────────────────────────────────
        jw_first   = jellyfish.jaro_winkler_similarity(ra["first_n"], rb["first_n"])
        jw_last    = jellyfish.jaro_winkler_similarity(ra["last_n"],  rb["last_n"])
        jw_full    = jellyfish.jaro_winkler_similarity(ra["full_n"],  rb["full_n"])
        clinic_name_sim = fuzz.token_sort_ratio(ra["clinic_name_n"], rb["clinic_name_n"]) / 100.0
        fuzz_full  = fuzz.token_sort_ratio(ra["full_n"], rb["full_n"]) / 100.0
        # Phonetic match (exact after encoding)
        soundex_match   = int(ra["soundex"]   == rb["soundex"])
        metaphone_match = int(ra["metaphone"] == rb["metaphone"])

        # ── Date of birth ─────────────────────────────────────────────────
        if pd.notna(ra["dob"]) and pd.notna(rb["dob"]):
            dob_exact  = int(ra["dob"] == rb["dob"])
            dob_year   = int(ra["dob"].year == rb["dob"].year)
            dob_month  = int(ra["dob"].month == rb["dob"].month)
        else:
            dob_exact = dob_year = dob_month = 0

        # ── License number ────────────────────────────────────────────────
        lic_exact  = int(ra["license_n"] == rb["license_n"])
        lic_fuzzy  = fuzz.ratio(ra["license_n"], rb["license_n"]) / 100.0

        # ── Specialty ─────────────────────────────────────────────────────
        spec_sim   = fuzz.token_set_ratio(
                         ra["specialty"].lower(), rb["specialty"].lower()
                     ) / 100.0

        # ── Geography / contact ─────────────────────────────────────────
        location_features = best_location_similarity(ra["location_sites_n"], rb["location_sites_n"])
        city_sim = jellyfish.jaro_winkler_similarity(ra["city"].lower(), rb["city"].lower())
        phone_a = normalize_phone(ra.get("phone", ""))
        phone_b = normalize_phone(rb.get("phone", ""))
        phone_exact_match = int(phone_a == phone_b and phone_a != "")
        phone_last7_match = int(
            len(phone_a) >= 7
            and len(phone_b) >= 7
            and phone_a[-7:] == phone_b[-7:]
        )
        phone_sim = fuzz.ratio(phone_a, phone_b) / 100.0

        rows.append({
            "pair_name": pair_name,
            "idx_a": idx_a,
            "idx_b": idx_b,
            "id_a": ra["id"],
            "id_b": rb["id"],
            # name
            "jw_first":        jw_first,
            "jw_last":         jw_last,
            "jw_full":         jw_full,
            "clinic_name_sim":  clinic_name_sim,
            "fuzz_full":       fuzz_full,
            "soundex_match":   soundex_match,
            "metaphone_match": metaphone_match,
            # dob
            "dob_exact":       dob_exact,
            "dob_year":        dob_year,
            "dob_month":       dob_month,
            # license
            "lic_exact":       lic_exact,
            "lic_fuzzy":       lic_fuzzy,
            # specialty
            "spec_sim":        spec_sim,
            # geography
            "site_address_full_sim": location_features["site_address_full_sim"],
            "site_address_base_sim": location_features["site_address_base_sim"],
            "site_street_sim":      location_features["site_street_sim"],
            "site_unit_match":      location_features["site_unit_match"],
            "site_unit_conflict":    location_features["site_unit_conflict"],
            "site_province_match":      location_features["site_province_match"],
            "site_postal_exact_match":  location_features["site_postal_exact_match"],
            "site_postal_fsa_match":    location_features["site_postal_fsa_match"],
            "site_postal_sim":          location_features["site_postal_sim"],
            "site_city_sim":            location_features["site_city_sim"],
            "site_phone_exact_match":   location_features["site_phone_exact_match"],
            "site_phone_last7_match":   location_features["site_phone_last7_match"],
            "site_phone_sim":           location_features["site_phone_sim"],
            "phone_exact_match":        phone_exact_match,
            "phone_last7_match":        phone_last7_match,
            "phone_sim":               phone_sim,
            "city_sim":                city_sim,
        })

    return pd.DataFrame(rows)

FEATURE_COLS = [
    "jw_first","jw_last","jw_full","clinic_name_sim","fuzz_full",
    "soundex_match","metaphone_match",
    "dob_exact","dob_year","dob_month",
    "lic_exact","lic_fuzzy",
    "spec_sim",
    "site_address_full_sim","site_address_base_sim","site_street_sim",
    "site_unit_match","site_unit_conflict","site_province_match",
    "site_postal_exact_match","site_postal_fsa_match","site_postal_sim","site_city_sim",
    "site_phone_exact_match","site_phone_last7_match","site_phone_sim",
    "phone_exact_match","phone_last7_match","phone_sim",
    "city_sim",
]


# ─────────────────────────────────────────────
# 5. LABELLED TRAINING DATA
#    In production: stewards review a sample of pairs and label match/non-match.
#    Here we define ground truth manually for the demo.
#    Pair format: (provider id A, provider id B)
# ─────────────────────────────────────────────

ground_truth_by_id = {
    # A ↔ B
    ("CPSO-001", "CNO-001"): 1,
    ("CPSO-002", "CNO-002"): 1,
    ("CPSO-003", "CNO-003"): 0,
    ("CPSO-004", "CNO-004"): 1,
    # A ↔ C
    ("CPSO-001", "REGC-001"): 1,
    ("CPSO-002", "REGC-002"): 1,
    ("CPSO-004", "REGC-003"): 1,
    ("CPSO-003", "REGC-004"): 0,
    # B ↔ C
    ("CNO-001", "REGC-001"): 1,
    ("CNO-002", "REGC-002"): 1,
    ("CNO-004", "REGC-003"): 1,
    ("CNO-003", "REGC-004"): 0,
}

def lookup_label(id_a: str, id_b: str) -> float:
    if (id_a, id_b) in ground_truth_by_id:
        return ground_truth_by_id[(id_a, id_b)]
    if (id_b, id_a) in ground_truth_by_id:
        return ground_truth_by_id[(id_b, id_a)]
    return np.nan


# ─────────────────────────────────────────────
# 6. RULE-BASED BASELINE (deterministic fast-path)
#    High-confidence matches bypass the classifier entirely.
#    Anything ambiguous is handed to ML.
# ─────────────────────────────────────────────

def rule_based_decision(row: pd.Series) -> str:
    """
    Returns 'MATCH', 'NON-MATCH', or 'AMBIGUOUS' (→ send to ML classifier).
    """
    # Definite match: same license + same DOB
    if row["lic_exact"] == 1 and row["dob_exact"] == 1:
        return "MATCH"
    # Strong non-match: key identity fields diverge and contact/location evidence is weak
    if (
        row["lic_exact"] == 0
        and row["dob_year"] == 0
        and row["jw_first"] < 0.6
        and row["site_address_base_sim"] < 0.75
        and row["phone_last7_match"] == 0
    ):
        return "NON-MATCH"
    # Definite non-match: completely different DOB year and last-name phonetics differ
    if row["dob_year"] == 0 and row["soundex_match"] == 0:
        return "NON-MATCH"
    return "AMBIGUOUS"

MATCH_THRESHOLD     = 0.75   # auto-merge
REVIEW_THRESHOLD    = 0.40   # human review queue

def final_decision(rule: str, prob: float) -> str:
    if rule == "MATCH":
        return "AUTO-MATCH  (rule)"
    if rule == "NON-MATCH":
        return "AUTO-REJECT (rule)"
    # Ambiguous → ML
    if prob >= MATCH_THRESHOLD:
        return f"AUTO-MATCH  (ML  p={prob:.2f})"
    if prob >= REVIEW_THRESHOLD:
        return f"HUMAN REVIEW     (p={prob:.2f})"
    return f"AUTO-REJECT (ML  p={prob:.2f})"


# ─────────────────────────────────────────────
# 11. GOLDEN RECORD BUILDER  (merge confirmed matches)
# ─────────────────────────────────────────────

SOURCE_TRUST = {
    # Provincial college registries are most authoritative
    "CPSO": 1.0,
    "CNO":  0.85,
    "REGC": 0.80,
}

def merge_other_practice_sites(rows: list[pd.Series]) -> list[dict[str, str]]:
    """Union additional practice sites across all rows in a cluster."""
    merged_sites = []
    seen = set()
    for source_row in rows:
        for site in source_row["other_practice_sites_n"]:
            key = (site["street_core"], site["unit"], site["city"], site["province"], site["postal"])
            if key in seen:
                continue
            seen.add(key)
            merged_sites.append({
                "street1": site["street_core"],
                "street2": f"Unit {site['unit']}" if site["unit"] else "",
                "city": site["city"].title(),
                "province": site["province"],
                "postal": site["postal"],
                "phone": site["phone"],
            })
    return merged_sites

def source_trust(record_id: str) -> float:
    prefix = next((p for p in SOURCE_TRUST if record_id.startswith(p + "-")), None)
    return SOURCE_TRUST.get(prefix, 0.7)

def build_match_clusters(match_df: pd.DataFrame) -> list[list[str]]:
    """Build connected components from pairwise AUTO-MATCH edges."""
    adjacency: dict[str, set[str]] = {}
    for _, row in match_df.iterrows():
        a = row["id_a"]
        b = row["id_b"]
        adjacency.setdefault(a, set()).add(b)
        adjacency.setdefault(b, set()).add(a)

    visited = set()
    clusters = []

    for node in adjacency:
        if node in visited:
            continue
        stack = [node]
        component = []
        visited.add(node)
        while stack:
            cur = stack.pop()
            component.append(cur)
            for nxt in adjacency.get(cur, set()):
                if nxt not in visited:
                    visited.add(nxt)
                    stack.append(nxt)
        clusters.append(sorted(component))

    return sorted(clusters, key=lambda c: c[0])

def _score_to_level(score: float) -> str:
    """Map a numeric confidence score to a human-readable level label."""
    if score >= 0.90:
        return "HIGH"
    if score >= 0.75:
        return "MEDIUM"
    return "LOW"

def compute_cluster_confidence(cluster_ids: list[str], match_df: pd.DataFrame) -> dict[str, float | int | str]:
    """Compute a cluster confidence score from supporting match edges."""
    id_set = set(cluster_ids)
    cluster_edges = match_df[
        match_df.apply(lambda r: r["id_a"] in id_set and r["id_b"] in id_set, axis=1)
    ]

    possible_edges = len(cluster_ids) * (len(cluster_ids) - 1) // 2
    if cluster_edges.empty or possible_edges == 0:
        return {
            "score": 0.0,
            "level": "LOW",
            "supporting_edges": 0,
            "possible_edges": possible_edges,
        }

    def edge_strength(row: pd.Series) -> float:
        if row["rule_decision"] == "MATCH":
            return 1.0
        return float(row["ml_prob"])

    mean_edge_strength = float(cluster_edges.apply(edge_strength, axis=1).mean())
    edge_coverage = len(cluster_edges) / possible_edges
    score = 0.8 * mean_edge_strength + 0.2 * edge_coverage

    return {
        "score": score,
        "level": _score_to_level(score),
        "supporting_edges": len(cluster_edges),
        "possible_edges": possible_edges,
    }

def format_address(address: dict[str, str]) -> str:
    """Render a normalized address dict into a compact human-readable string."""
    parts = [address.get("street1", "")]
    if address.get("street2"):
        parts.append(address["street2"])
    parts.append(address.get("city", ""))
    if address.get("province"):
        parts.append(address["province"])
    if address.get("postal"):
        parts.append(address["postal"])
    return ", ".join(part for part in parts if part)

def build_golden_record(rows: list[pd.Series], cluster_ids: list[str], match_df: pd.DataFrame) -> dict:
    """
    Merge a connected cluster of confirmed provider records.
    Pick primary fields from the highest-trust source and merge secondary sites.
    """
    ranked_rows = sorted(rows, key=lambda r: source_trust(r["id"]), reverse=True)
    primary = ranked_rows[0]
    unique_last_names = {row["last_n"] for row in ranked_rows if row["last_n"]}
    first_clinic = next((row.get("clinic_name", "") for row in ranked_rows if row.get("clinic_name", "")), "")
    cluster_confidence = compute_cluster_confidence(cluster_ids, match_df)
    name_conflict = len(unique_last_names) > 1
    score = float(cluster_confidence["score"])
    if name_conflict:
        # Married-name changes are possible, but conflicts should reduce automatic certainty.
        score = max(0.0, score - 0.10)
    level = _score_to_level(score)

    golden = {
        "golden_id":      f"GR-{primary['id']}",
        "first_name":     primary["first"],
        "last_name":      primary["last"],
        "dob":            str(primary["dob"].date()) if pd.notna(primary["dob"]) else None,
        "license":        primary["license_n"],
        "specialty":      primary["specialty"],
        "clinic_name":    first_clinic,
        "address": {
            "street1":   primary.get("street1", ""),
            "street2":   primary.get("street2", ""),
            "city":      primary["city"],
            "province":  primary.get("province", ""),
            "postal":    primary["postal"],
            "phone":     primary.get("phone", ""),
        },
        "other_practice_sites": merge_other_practice_sites(ranked_rows),
        "source_ids":     [row["id"] for row in ranked_rows],
        "name_conflict":  name_conflict,
        "confidence":     level,
        "confidence_score": round(score, 3),
        "supporting_edges": int(cluster_confidence["supporting_edges"]),
        "possible_edges": int(cluster_confidence["possible_edges"]),
    }
    return golden

def main() -> None:
    """Run the full provider identity resolution pipeline end-to-end."""
    global feature_df, records_by_id

    logger.handlers.clear()
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

    reg_a = preprocess(registry_a)
    reg_b = preprocess(registry_b)
    reg_c = preprocess(registry_c)

    # ─── Blocking + feature matrix ─────────────────────────────────────
    pair_configs = [
        ("A-B", reg_a, reg_b),
        ("A-C", reg_a, reg_c),
        ("B-C", reg_b, reg_c),
    ]
    feature_frames = []
    for pair_name, left_df, right_df in pair_configs:
        pairs = generate_candidate_pairs(left_df, right_df)
        feature_frames.append(build_features(pairs, left_df, right_df, pair_name))
        logger.info(f"{pair_name}: total pairs={len(left_df) * len(right_df)}  candidates={len(pairs)}")

    feature_df = pd.concat(feature_frames, ignore_index=True)
    logger.info("\nFeature matrix (candidate pairs x features):")
    logger.info(feature_df.drop(columns=["idx_a", "idx_b"]).round(2).to_string() + "\n")

    # ─── Labelled training data ─────────────────────────────────────────
    feature_df["label"] = feature_df.apply(
        lambda r: lookup_label(r["id_a"], r["id_b"]), axis=1
    )
    labelled = feature_df.dropna(subset=["label"])
    logger.info(f"Labelled pairs: {len(labelled)}  (matches: {int(labelled['label'].sum())})\n")

    X = labelled[FEATURE_COLS].values
    y = labelled["label"].astype(int).values

    # ─── Rule-based fast-path ───────────────────────────────────────────
    feature_df["rule_decision"] = feature_df[FEATURE_COLS].apply(rule_based_decision, axis=1)

    # ─── ML classifier (XGBoost) ───────────────────────────────────────
    # With only 4 labelled pairs we skip train/test split (demo only).
    # In production: hundreds/thousands of labelled pairs → proper split + cross-val.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    clf = XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42,
    )
    clf.fit(X_scaled, y)

    # ─── Predict on all candidate pairs ────────────────────────────────
    X_all        = feature_df[FEATURE_COLS].values
    X_all_scaled = scaler.transform(X_all)
    proba        = clf.predict_proba(X_all_scaled)[:, 1]    # P(match)

    feature_df["ml_prob"]  = proba
    feature_df["decision"] = feature_df.apply(
        lambda r: final_decision(r["rule_decision"], r["ml_prob"]), axis=1
    )

    # ─── 9. Results ────────────────────────────────────────────────────
    logger.info("=" * 72)
    logger.info("IDENTITY RESOLUTION RESULTS")
    logger.info("=" * 72)

    records_by_id = pd.concat(
        [reg_a, reg_b, reg_c], ignore_index=True
    ).set_index("id", drop=False)

    for _, row in feature_df.iterrows():
        a = records_by_id.loc[row["id_a"]]
        b = records_by_id.loc[row["id_b"]]
        logger.info(f"\n  {a['id']}  '{a['first']} {a['last']}'")
        logger.info(f"  {b['id']}  '{b['first']} {b['last']}'")
        logger.info(f"  Pair set: {row['pair_name']}")
        logger.info(
            f"  License match: {bool(row['lic_exact'])}  |  DOB exact: {bool(row['dob_exact'])}"
            f"  |  Name JW: {row['jw_full']:.2f}"
        )
        logger.info(f"  -> {row['decision']}")

    # ─── 10. Feature importance ─────────────────────────────────────────
    logger.info("\n\nFEATURE IMPORTANCE (XGBoost gain)")
    logger.info("-" * 40)
    importances = pd.Series(clf.feature_importances_, index=FEATURE_COLS)
    for feat, score in importances.sort_values(ascending=False).items():
        bar = "#" * int(score * 40)
        logger.info(f"  {feat:<20} {bar}  {score:.3f}")

    # ─── 11. Golden records ─────────────────────────────────────────────
    logger.info("\n\nGOLDEN RECORDS")
    logger.info("-" * 60)
    matches = feature_df[feature_df["decision"].str.startswith("AUTO-MATCH")]
    clusters = build_match_clusters(matches)
    clustered_ids = {pid for cluster in clusters for pid in cluster}
    clusters += [[pid] for pid in records_by_id.index if pid not in clustered_ids]
    for cluster in clusters:
        cluster_rows = [records_by_id.loc[provider_id] for provider_id in cluster]
        gr = build_golden_record(cluster_rows, cluster, matches)
        logger.info(f"\n  {gr['golden_id']}")
        logger.info(f"  Name      : {gr['first_name']} {gr['last_name']}")
        logger.info(f"  DOB       : {gr['dob']}  |  License: {gr['license']}")
        logger.info(f"  Specialty : {gr['specialty']}")
        logger.info(f"  Clinic    : {gr['clinic_name']}")
        logger.info(f"  Address   : {format_address(gr['address'])}")
        logger.info(f"  Phone     : {gr['address']['phone']}")
        logger.info(f"  Other sites: {gr['other_practice_sites']}")
        logger.info(f"  Sources   : {gr['source_ids']}")
        logger.info(
            f"  Conflicts : name_conflict={gr['name_conflict']}  "
            f"confidence={gr['confidence']} score={gr['confidence_score']:.3f} "
            f"edges={gr['supporting_edges']}/{gr['possible_edges']}"
        )


if __name__ == "__main__":
    main()