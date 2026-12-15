# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

Python 3.11+, managed with **uv** (dependencies pinned in `uv.lock`; commit it when deps change).

```bash
uv sync                                   # install package + dev group (add --extra postgres / --extra ml)
uv run pytest                             # all tests
uv run pytest tests/test_cli_module_entry.py::test_status_subcommand_runs   # single test
uv run ruff check .                       # lint (line length 100, py311)
uv run mypy                               # type check (package: provider_registry)
uv run provider-registry status           # CLI (also: uv run python -m provider_registry)
uv run python -c "from provider_registry.db import session; session.create_all()"   # create schema
uv run --group poc python provider_identify_resolution_poc.py                     # run prototype
uv add <pkg>  /  uv add --group dev <pkg> # add dependencies
```

Pytest runs with `filterwarnings = error` (any warning fails a test), `--strict-markers` (only
`unit`, `integration`, `e2e`, `slow`, `network` are allowed) and `pythonpath = ["src"]`.

## Status

Early-stage. Implemented: config, DB schema, ingestion (readers + YAML mapping profiles),
normalisation, Canadian reference data, a minimal CLI. **Not yet built in the package:** matching
engine (blocking, Fellegi-Sunter scoring, clustering, survivorship), steward review workflow,
FastAPI search/ingest API, Alembic migrations. Some docstrings reference modules/files that do not
exist yet (e.g. `provider_registry.search`, `docs/canadian-provider-registries.md`,
`reference/data/*.yaml`). Tests are only CLI smoke tests.

`provider_identify_resolution_poc.py` is a standalone end-to-end prototype (pandas, recordlinkage,
XGBoost — `poc` dependency group). It is not imported by the package, and the package deliberately
corrects some of its assumptions (see identifiers below).

## Architecture

Pipeline: **readers → mapping profile → normalisation → `NormalizedRecord` → (future) matching / mastering / search**.

- `ingestion/readers.py` streams any of CSV/JSON/JSONL/XLSX into `RawRecord` dicts (`read_file`,
  `read_stream`, `detect_format`).
- `ingestion/mapping.py`: a `MappingProfile` (loaded from `ingestion/profiles/*.yaml`) says where
  each canonical attribute lives. Every field is a **list of candidate column names**; column keys
  are matched case- and separator-insensitively. `RecordMapper.map_row` calls the normalisation and
  reference functions to build a `NormalizedRecord`. Onboarding a new source = add a YAML profile,
  not code. Profile YAML comments document real source quirks (e.g. physician registers have no
  DOB; `street1` is often a facility name) — keep them accurate.
- `normalization/record.py`: `NormalizedRecord` is the frozen canonical value object every
  downstream stage consumes. Important semantics:
  - names are a list (former names expected; surname disagreement across sources is not evidence
    of different people);
  - locations carry tenure dates (locum vs host clinician at the same address);
  - `specialties == []` with `specialty_field_present == True` means general practitioner, not missing data.
- `normalization/identifiers.py`: every `Identifier` has a `system` namespace (Canada Health Infoway
  NamingSystem URIs per province + profession). Licence numbers are only comparable **within** a
  system; never compare bare licence strings across registries. Identifier mismatch is weak
  evidence (numbers get reassigned); MINC is the only permanent one.
- `reference/`: colleges, identifier namespaces, licence formats, enums, specialty and vocabulary
  crosswalks. Crosswalks are **total** — unmapped input returns an `UNKNOWN` member rather than
  raising.
- `db/`: SQLAlchemy 2.0 models. Source records (`SourceRecord` + names/identifiers/locations/
  specialties) are kept as received and linked to a mastered `Provider` via `ProviderSourceLink`,
  so every golden-record attribute is traceable. Also `ResolutionRun`, `CandidatePair`,
  `MatchConstraint`, `ReviewTask`, append-only `AuditEvent`. `db/session.py` manages a global
  engine (`get_engine`/`set_engine`/`session_scope`); on SQLite `create_all` also creates an FTS5
  table for provider search.
- `config.py`: pydantic-settings, `PR_` env prefix, `__` for nested settings, nested groups
  `PR_MATCH_*` and `PR_ADDRESS_*`; `get_settings()` is `lru_cache`d. Default DB is SQLite
  `./provider_registry.db`.

## Matching design constraints (for when the engine is built)

- Conservative: a false merge is far worse than a missed merge. Auto-merge ≥ 0.92, steward review
  ≥ 0.55 (review threshold must be ≤ auto-merge).
- Default scorer is deterministic, auditable Fellegi-Sunter (no training data); supervised scorer
  only via the optional `ml` extra.
- Blocking is bounded: drop oversized blocks, cap candidate pairs.
- Shared practice location counts as evidence only when tenures overlap (`periods_overlap`).
- Canada Post AddressComplete validation is off by default, cached, and capped per ingest job
  (metered service).
