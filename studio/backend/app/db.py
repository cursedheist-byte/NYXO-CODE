"""SQLite engine and session helpers."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.orm import Session, sessionmaker

from .config import get_settings
from .models import Base

_settings = get_settings()
_settings.ensure_directories()
_engine = create_engine(
    f"sqlite:///{_settings.database_path.as_posix()}",
    connect_args={"check_same_thread": False},
    future=True,
)


@event.listens_for(_engine, "connect")
def _sqlite_pragmas(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.close()


SessionLocal = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False, future=True)


def init_db() -> None:
    Base.metadata.create_all(_engine)
    _migrate_added_columns()


def _migrate_added_columns() -> None:
    """Add columns introduced after the first Studio release without touching data."""

    additions = {
        "repositories": {
            "stage": "VARCHAR(32)",
            "notes": "TEXT",
            "last_activity_at": "VARCHAR(64)",
        },
        "jobs": {
            "stage": "VARCHAR(32)",
            "attempt": "INTEGER DEFAULT 0",
            "last_activity_at": "VARCHAR(64)",
        },
    }
    inspector = inspect(_engine)
    with _engine.begin() as connection:
        for table, columns in additions.items():
            existing = {column["name"] for column in inspector.get_columns(table)}
            for name, definition in columns.items():
                if name not in existing:
                    connection.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {definition}"))


@contextmanager
def session_scope() -> Iterator[Session]:
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Iterator[Session]:
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()