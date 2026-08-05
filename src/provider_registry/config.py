"""Runtime configuration.

All settings are environment driven so the same image can run locally, in CI and
in production. Prefix every variable with ``PR_`` (e.g. ``PR_DATABASE_URL``).
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class MatchingSettings(BaseSettings):
    """Thresholds and switches for the identity-resolution engine.

    The defaults are deliberately conservative: in a regulated provider master
    data domain a false merge (two clinicians collapsed into one identity) is far
    more damaging than a missed merge, because it can misroute claims, referrals
    and discipline history. Missed merges surface as duplicate search hits;
    false merges silently corrupt an individual's professional record.
    """

    model_config = SettingsConfigDict(env_prefix="PR_MATCH_", extra="ignore")

    auto_merge_threshold: float = Field(
        default=0.92,
        ge=0.0,
        le=1.0,
        description="Score at or above which a pair is auto-merged without review.",
    )
    review_threshold: float = Field(
        default=0.55,
        ge=0.0,
        le=1.0,
        description="Score at or above which a pair enters the steward review queue.",
    )
    scorer: Literal["fellegi_sunter", "supervised"] = Field(
        default="fellegi_sunter",
        description=(
            "fellegi_sunter is the deterministic, auditable default and needs no "
            "training data. supervised requires the 'ml' extra plus a trained model."
        ),
    )
    supervised_model_path: Path | None = Field(
        default=None,
        description="Path to a persisted supervised scorer, used when scorer='supervised'.",
    )
    max_block_size: int = Field(
        default=200,
        ge=2,
        description=(
            "Blocks larger than this are discarded as non-discriminating. Prevents the "
            "quadratic blow-up seen when blocking on low-cardinality or empty keys."
        ),
    )
    max_candidate_pairs: int = Field(
        default=2_000_000,
        ge=1,
        description="Hard ceiling on candidate pairs generated in a single resolution run.",
    )
    require_date_overlap_for_location_evidence: bool = Field(
        default=True,
        description=(
            "Only credit shared-practice-location evidence when the two role tenures "
            "overlap in time. Locums legitimately appear at a host clinic's address for "
            "as little as 30 days and would otherwise be merged with the host."
        ),
    )

    @field_validator("review_threshold")
    @classmethod
    def _review_below_auto(cls, value: float, info) -> float:
        auto = info.data.get("auto_merge_threshold")
        if auto is not None and value > auto:
            raise ValueError("review_threshold must be <= auto_merge_threshold")
        return value


class AddressValidationSettings(BaseSettings):
    """Canada Post AddressComplete (or another vendor) configuration.

    AddressComplete is metered as an *interactive* typeahead service: Canada Post
    enforces a Find:Retrieve call ratio and returns error 14 ("Free service limit
    exceeded") when a caller issues many Finds without corresponding Retrieves.
    That makes it the wrong tool for unbounded bulk cleansing, so validation here
    is opt-in, cached, and rate limited.
    """

    model_config = SettingsConfigDict(env_prefix="PR_ADDRESS_", extra="ignore")

    provider: Literal["disabled", "canada_post"] = "disabled"
    canada_post_api_key: str | None = None
    canada_post_base_url: str = "https://ws1.postescanada-canadapost.ca/AddressComplete/Interactive"
    timeout_seconds: float = Field(default=10.0, gt=0)
    max_calls_per_run: int = Field(
        default=500,
        ge=0,
        description="Per-ingest-job ceiling on outbound validation calls.",
    )
    cache_ttl_seconds: int = Field(default=60 * 60 * 24 * 30, ge=0)


class Settings(BaseSettings):
    """Top-level application settings."""

    model_config = SettingsConfigDict(
        env_prefix="PR_",
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        extra="ignore",
    )

    environment: Literal["local", "test", "staging", "production"] = "local"
    debug: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_format: Literal["json", "text"] = "json"

    database_url: str = "sqlite+pysqlite:///./provider_registry.db"
    database_echo: bool = False
    database_pool_size: int = Field(default=5, ge=1)
    database_max_overflow: int = Field(default=10, ge=0)

    api_title: str = "Canadian Provider Registry API"
    api_root_path: str = ""
    api_page_size_default: int = Field(default=25, ge=1, le=200)
    api_page_size_max: int = Field(default=200, ge=1, le=1000)

    # Ingestion guard rails.
    ingest_max_upload_bytes: int = Field(default=256 * 1024 * 1024, ge=1)
    ingest_batch_size: int = Field(default=1000, ge=1)
    ingest_allow_local_paths: bool = Field(
        default=True,
        description="Permit /ingest/jobs requests that reference a server-side file path.",
    )
    ingest_local_path_roots: tuple[Path, ...] = Field(
        default=(),
        description=(
            "Allow-list of directories from which server-side file paths may be read. "
            "Empty means any readable path, which is only appropriate outside production."
        ),
    )

    matching: MatchingSettings = Field(default_factory=MatchingSettings)
    address_validation: AddressValidationSettings = Field(default_factory=AddressValidationSettings)

    @field_validator("ingest_local_path_roots", mode="before")
    @classmethod
    def _split_roots(cls, value):
        if isinstance(value, str):
            return tuple(Path(p.strip()) for p in value.split(",") if p.strip())
        return value

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def is_production(self) -> bool:
        return self.environment == "production"


@functools.lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()


def reset_settings_cache() -> None:
    """Clear the settings cache. Used by tests that mutate the environment."""
    get_settings.cache_clear()
