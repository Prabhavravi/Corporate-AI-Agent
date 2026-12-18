"""Local-first data access primitives for the Corporate Operations Assistant."""

from .database import DatabaseConfig, DatabaseConfigError, connect, initialize_database
from .data_access import QuerySafetyError, SafeQueryRepository

__all__ = [
    "DatabaseConfig",
    "DatabaseConfigError",
    "QuerySafetyError",
    "SafeQueryRepository",
    "connect",
    "initialize_database",
]
