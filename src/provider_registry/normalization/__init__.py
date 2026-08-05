"""Normalisation layer.

Turns heterogeneous registry extracts into the single canonical
:class:`~provider_registry.normalization.record.NormalizedRecord` shape that
matching, mastering and search all consume.
"""

from .addresses import (
    EMPTY_ADDRESS,
    Address,
    build_address,
    looks_like_facility_line,
    normalize_address_line,
    parse_one_line_address,
)
from .dates import EMPTY_DATE, PartialDate, parse_date, parse_optional_date, periods_overlap
from .identifiers import (
    Identifier,
    best_shared_identifier,
    conflicting_identifiers,
    normalize_identifier,
    normalize_identifier_value,
    validate_minc,
)
from .names import (
    EMPTY_NAME,
    NICKNAMES,
    ParsedName,
    given_names_compatible,
    looks_like_organisation,
    parse_display_name,
    parse_structured_name,
    resolve_name,
)
from .phone import EMPTY_PHONE, PhoneNumber, normalize_phone, phones_agree
from .postal import EMPTY_POSTAL, PostalCode, extract_postal_code, fsa_of, normalize_postal_code
from .record import (
    LocationRecord,
    NameRecord,
    NormalizedRecord,
    SpecialtyRecord,
    compute_content_hash,
)
from .text import (
    clean_str,
    compact_key,
    fold_accents,
    is_blank,
    normalize_key,
    normalize_upper,
    squash_whitespace,
    tokens,
)

__all__ = [
    "EMPTY_ADDRESS",
    "EMPTY_DATE",
    "EMPTY_NAME",
    "EMPTY_PHONE",
    "EMPTY_POSTAL",
    "NICKNAMES",
    "Address",
    "Identifier",
    "LocationRecord",
    "NameRecord",
    "NormalizedRecord",
    "ParsedName",
    "PartialDate",
    "PhoneNumber",
    "PostalCode",
    "SpecialtyRecord",
    "best_shared_identifier",
    "build_address",
    "clean_str",
    "compact_key",
    "compute_content_hash",
    "conflicting_identifiers",
    "extract_postal_code",
    "fold_accents",
    "fsa_of",
    "given_names_compatible",
    "is_blank",
    "looks_like_facility_line",
    "looks_like_organisation",
    "normalize_address_line",
    "normalize_identifier",
    "normalize_identifier_value",
    "normalize_key",
    "normalize_phone",
    "normalize_postal_code",
    "normalize_upper",
    "parse_date",
    "parse_display_name",
    "parse_one_line_address",
    "parse_optional_date",
    "parse_structured_name",
    "periods_overlap",
    "phones_agree",
    "resolve_name",
    "squash_whitespace",
    "tokens",
    "validate_minc",
]
