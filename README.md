# Healthcare Provider MDM

A master data management (MDM) toolkit for Canadian healthcare provider data. It ingests provider
extracts from regulatory colleges, payers, benefits networks and auto-insurance rails, normalises
them into one canonical record, and resolves duplicates into a single mastered provider identity
with full provenance.

The Python package is `provider-registry`.

> **Status: early-stage.** The schema, configuration, file readers, mapping profiles,
> normalisation layer and Canadian reference data are in place. The matching engine, steward review
> workflow and search API are designed (see the data model and settings) but not yet built in the
> package. A working end-to-end prototype of the matching pipeline lives in
> [`provider_identify_resolution_poc.py`](provider_identify_resolution_poc.py).

## What's here

| Area | Path | What it does |
| --- | --- | --- |
| Configuration | `src/provider_registry/config.py` | Environment-driven settings (`PR_` prefix): database, API paging, ingestion limits, match thresholds, address validation |
| Data model | `src/provider_registry/db/` | SQLAlchemy 2.0 schema for source records, mastered providers, resolution runs, candidate pairs, steward constraints, review tasks and an append-only audit trail |
| Ingestion | `src/provider_registry/ingestion/` | Streaming readers (CSV, JSON, JSONL, XLSX) and declarative YAML mapping profiles from source columns to the canonical record |
| Normalisation | `src/provider_registry/normalization/` | Names, addresses, postal codes, phone numbers, dates and identifiers, producing an immutable `NormalizedRecord` |
| Reference data | `src/provider_registry/reference/` | Regulatory college catalogue, identifier namespaces (Canadian URI Registry NamingSystems), licence formats, specialty and vocabulary crosswalks |
| CLI | `src/provider_registry/cli.py` | `provider-registry` command (currently `--version` and `status`) |
| Prototype | `provider_identify_resolution_poc.py` | End-to-end identity resolution demo on sample data from three registries |

### Data model

```
RegistrySource ──< IngestJob ──< SourceRecord ──┬─< SourceName
                                                ├─< SourceIdentifier
                                                ├─< SourceLocation
                                                └─< SourceSpecialty
                                                      │
                                CandidatePair >───────┤
                                                      │
Provider (master) ──< ProviderSourceLink >────────────┘
   ├─< ProviderIdentifier / ProviderName / ProviderLocation / ProviderSpecialty

ResolutionRun, MatchConstraint, ReviewTask, AuditEvent
```

Source records are kept as received (after normalisation) and linked to a mastered `Provider`
cluster, so every golden-record attribute can be traced back to the registry that supplied it.

### Mapping profiles

Onboarding a new registry means adding a YAML file, not writing code. Each canonical field lists
candidate column names that are tried in order, so one profile can absorb small schema changes
between extracts. Built-in profiles:

- `college_physician_register`
- `college_nursing_register`
- `college_dental_register`
- `provincial_payer`
- `benefits_network`
- `auto_insurance_facility`
- `generic_provider_file`

The profiles record real-world quirks of each source. For example, public physician registers
publish no date of birth, publish only the most recent former name, and sometimes put a facility
name in the first street line.

### Matching design

The settings define how the matching engine is meant to behave:

- **Conservative by default.** A false merge (two clinicians collapsed into one) is treated as far
  worse than a missed merge. Pairs scoring ≥ 0.92 merge automatically; pairs ≥ 0.55 go to a steward
  review queue.
- **Auditable scoring.** The default scorer is a deterministic Fellegi-Sunter model that needs no
  training data. A supervised scorer is optional (`ml` extra).
- **Bounded blocking.** Oversized blocks are dropped and candidate pairs are capped to avoid
  quadratic blow-up.
- **Locum-aware.** A shared practice location only counts as evidence when the two tenures overlap
  in time.
- **Optional address validation** through Canada Post AddressComplete. It's off by default, cached
  and capped per ingest job, because the service is metered for interactive use.

## Getting started

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). Dependencies are pinned in `uv.lock`.

```bash
git clone https://github.com/healthdots-jzhu/healthcare-provider-mdm.git
cd healthcare-provider-mdm
uv sync                          # creates .venv with the package and dev tools
                                 # add --extra postgres and/or --extra ml as needed

uv run provider-registry status  # or: uv run python -m provider_registry status
```

To add or upgrade a dependency, use `uv add <package>` (or `uv add --group dev <package>`) and
commit the updated `uv.lock`.

By default the registry uses a local SQLite file (`./provider_registry.db`). Create the schema:

```bash
uv run python -c "from provider_registry.db import session; session.create_all()"
```

### Configuration

All settings come from environment variables or a `.env` file. Nested settings use `__`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `PR_ENVIRONMENT` | `local` | `local`, `test`, `staging` or `production` |
| `PR_DATABASE_URL` | `sqlite+pysqlite:///./provider_registry.db` | Any SQLAlchemy URL (install the `postgres` extra for PostgreSQL) |
| `PR_LOG_FORMAT` | `json` | `json` or `text` |
| `PR_INGEST_LOCAL_PATH_ROOTS` | *(any path)* | Comma-separated allow-list of server-side ingest directories; set this in production |
| `PR_MATCH_AUTO_MERGE_THRESHOLD` | `0.92` | Score for automatic merge |
| `PR_MATCH_REVIEW_THRESHOLD` | `0.55` | Score for steward review (must be ≤ auto-merge) |
| `PR_MATCH_SCORER` | `fellegi_sunter` | `fellegi_sunter` or `supervised` |
| `PR_ADDRESS_PROVIDER` | `disabled` | `disabled` or `canada_post` |
| `PR_ADDRESS_CANADA_POST_API_KEY` | — | Required when address validation is on |

See `src/provider_registry/config.py` for the full list.

### Running the prototype

The prototype's extra libraries (pandas, scikit-learn, recordlinkage, XGBoost and others) are in
the `poc` dependency group, so they don't get installed with the package:

```bash
uv run --group poc python provider_identify_resolution_poc.py
```

It normalises sample records from three registries, generates blocked candidate pairs, builds
similarity features, combines rule-based decisions with an XGBoost classifier, clusters matches and
prints a golden record per provider with its sources and confidence.

### Tests

```bash
uv run pytest
uv run ruff check .
uv run mypy
```

Warnings are treated as errors (see `filterwarnings` in `pyproject.toml`). Test coverage is
minimal today (CLI smoke tests only).

## Roadmap

- Identity-resolution engine in the package (blocking, Fellegi-Sunter scoring, clustering,
  survivorship)
- Steward review workflow and match constraints
- FastAPI search and ingest API
- Alembic migrations
- Unit and integration tests

## License

[MIT](LICENSE) © 2026 HealthDots Solutions
