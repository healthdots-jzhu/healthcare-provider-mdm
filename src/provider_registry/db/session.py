"""Engine and session management."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from ..config import Settings, get_settings
from .base import Base

_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


def _apply_sqlite_pragmas(dbapi_connection: Any, _record: Any) -> None:
    """Enable the SQLite behaviour this schema depends on.

    ``foreign_keys`` is OFF by default in SQLite, which would silently disable
    every ``ON DELETE CASCADE`` in the schema. WAL and a busy timeout make
    concurrent ingest plus search viable for local and small deployments.
    """
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=10000")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
    finally:
        cursor.close()


def create_db_engine(settings: Settings | None = None, **overrides: Any) -> Engine:
    """Build an engine configured for the target dialect."""
    settings = settings or get_settings()
    url = overrides.pop("url", settings.database_url)
    kwargs: dict[str, Any] = {"echo": settings.database_echo, "future": True}

    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if ":memory:" in url or "mode=memory" in url:
            # A shared static pool is required for in-memory SQLite, otherwise
            # each connection gets its own empty database.
            kwargs["poolclass"] = StaticPool
    else:
        kwargs["pool_size"] = settings.database_pool_size
        kwargs["max_overflow"] = settings.database_max_overflow
        kwargs["pool_pre_ping"] = True

    kwargs.update(overrides)
    engine = create_engine(url, **kwargs)

    if engine.dialect.name == "sqlite":
        event.listen(engine, "connect", _apply_sqlite_pragmas)

    return engine


def get_engine(settings: Settings | None = None) -> Engine:
    """Return the process-wide engine, creating it on first use."""
    global _engine, _session_factory
    if _engine is None:
        _engine = create_db_engine(settings)
        _session_factory = sessionmaker(
            bind=_engine, autoflush=False, autocommit=False, expire_on_commit=False
        )
    return _engine


def get_session_factory(settings: Settings | None = None) -> sessionmaker[Session]:
    get_engine(settings)
    assert _session_factory is not None
    return _session_factory


def set_engine(engine: Engine) -> None:
    """Install a specific engine. Used by tests and by the CLI."""
    global _engine, _session_factory
    _engine = engine
    _session_factory = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
    )


def dispose_engine() -> None:
    """Tear down the engine and session factory."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None


@contextmanager
def session_scope(settings: Settings | None = None) -> Iterator[Session]:
    """Transactional session context manager.

    Commits on success, rolls back on any exception, and always closes.
    """
    factory = get_session_factory(settings)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def create_all(engine: Engine | None = None) -> None:
    """Create every table. Used for tests and first-run bootstrap.

    Production deployments should use Alembic migrations instead so that schema
    changes are versioned and reviewable.
    """
    target = engine or get_engine()
    Base.metadata.create_all(target)
    _create_search_index(target)


def drop_all(engine: Engine | None = None) -> None:
    target = engine or get_engine()
    _drop_search_index(target)
    Base.metadata.drop_all(target)


PROVIDER_FTS_TABLE = "provider_search"


def _create_search_index(engine: Engine) -> None:
    """Create the full-text search index when the dialect supports one.

    SQLite gets an FTS5 virtual table. PostgreSQL uses a GIN index over a
    generated ``tsvector`` instead, created by migration. Other dialects fall back
    to the LIKE-based path in :mod:`provider_registry.search`.
    """
    if engine.dialect.name != "sqlite":
        return
    with engine.begin() as connection:
        connection.execute(
            text(
                f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS {PROVIDER_FTS_TABLE} USING fts5(
                    provider_id UNINDEXED,
                    names,
                    identifiers,
                    organisations,
                    localities,
                    specialties,
                    tokenize = 'unicode61 remove_diacritics 2'
                )
                """
            )
        )


def _drop_search_index(engine: Engine) -> None:
    if engine.dialect.name != "sqlite":
        return
    with engine.begin() as connection:
        connection.execute(text(f"DROP TABLE IF EXISTS {PROVIDER_FTS_TABLE}"))


def supports_fts(engine: Engine | None = None) -> bool:
    """True when the connected database has the FTS index available."""
    target = engine or get_engine()
    if target.dialect.name != "sqlite":
        return False
    with target.connect() as connection:
        row = connection.execute(
            text("SELECT name FROM sqlite_master WHERE type='table' AND name=:name"),
            {"name": PROVIDER_FTS_TABLE},
        ).first()
    return row is not None


__all__ = [
    "PROVIDER_FTS_TABLE",
    "create_all",
    "create_db_engine",
    "dispose_engine",
    "drop_all",
    "get_engine",
    "get_session_factory",
    "session_scope",
    "set_engine",
    "supports_fts",
]
