"""Database configuration and initialization.

The application-facing layer deliberately exposes connection configuration and
schema initialization, while analytical execution is provided separately by
``SafeQueryRepository``. Credentials are read only from environment variables
and are never included in status output or exceptions raised by this module.
"""

from __future__ import annotations

import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


Backend = Literal["sqlite", "postgres"]
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_SCHEMA_PATH = _REPOSITORY_ROOT / "sql" / "schema.sql"


class DatabaseConfigError(ValueError):
    """Raised when database configuration is missing or unsafe to use."""


@dataclass(frozen=True)
class DatabaseConfig:
    """Provider-neutral database configuration.

    ``database_url`` is intentionally not printable and is only populated for
    the optional PostgreSQL adapter. Local development defaults to SQLite.
    """

    backend: Backend = "sqlite"
    sqlite_path: Path = Path("data/corporate_ops.sqlite3")
    database_url: str | None = None
    schema_path: Path = _DEFAULT_SCHEMA_PATH

    @classmethod
    def from_env(cls) -> "DatabaseConfig":
        backend_value = os.getenv("CORP_DB_BACKEND", "sqlite").strip().lower()
        if backend_value not in {"sqlite", "postgres"}:
            raise DatabaseConfigError("CORP_DB_BACKEND must be 'sqlite' or 'postgres'")

        sqlite_path = Path(os.getenv("CORP_SQLITE_PATH", "data/corporate_ops.sqlite3"))
        database_url = os.getenv("CORP_DATABASE_URL") or os.getenv("SUPABASE_DATABASE_URL")
        schema_path = Path(os.getenv("CORP_SCHEMA_PATH", str(_DEFAULT_SCHEMA_PATH)))
        config = cls(
            backend=backend_value,  # type: ignore[arg-type]
            sqlite_path=sqlite_path,
            database_url=database_url,
            schema_path=schema_path,
        )
        config.validate()
        return config

    def validate(self) -> None:
        if self.backend == "postgres" and not self.database_url:
            raise DatabaseConfigError(
                "PostgreSQL requires CORP_DATABASE_URL or SUPABASE_DATABASE_URL"
            )
        if self.backend == "sqlite" and not str(self.sqlite_path).strip():
            raise DatabaseConfigError("CORP_SQLITE_PATH must not be empty")
        if not self.schema_path.is_file():
            raise DatabaseConfigError(f"Schema file not found: {self.schema_path}")

    @property
    def display_target(self) -> str:
        """Return a credential-free target description for CLI output."""

        if self.backend == "sqlite":
            return f"sqlite:{self.sqlite_path}"
        return "postgres:<configured URL>"


def connect(config: DatabaseConfig) -> Any:
    """Open a provider connection with safe local defaults.

    The returned connection is intentionally generic so future repositories can
    switch providers without changing agent logic. PostgreSQL is optional and
    imports ``psycopg`` only when explicitly selected.
    """

    config.validate()
    if config.backend == "sqlite":
        config.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        # Tool execution has a bounded worker thread. Allow the connection to
        # be used by that one worker while the repository remains read-only;
        # callers must still serialize shared connections at the service layer.
        connection = sqlite3.connect(config.sqlite_path, check_same_thread=False)
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    try:
        import psycopg  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - optional dependency path
        raise DatabaseConfigError(
            "PostgreSQL support requires the optional psycopg dependency"
        ) from exc
    return psycopg.connect(config.database_url)


def initialize_database(config: DatabaseConfig) -> None:
    """Create the schema using the configured provider."""

    config.validate()
    schema_sql = config.schema_path.read_text(encoding="utf-8")
    connection = connect(config)
    try:
        if config.backend == "sqlite":
            connection.executescript(schema_sql)
        else:  # pragma: no cover - optional dependency path
            with connection.cursor() as cursor:
                cursor.execute(schema_sql)
            connection.commit()
    finally:
        connection.close()
