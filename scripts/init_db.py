#!/usr/bin/env python3
"""Initialize the configured local or optional PostgreSQL database."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from corporate_ops.database import DatabaseConfig, DatabaseConfigError, initialize_database  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=("sqlite", "postgres"),
        help="Override CORP_DB_BACKEND for this invocation.",
    )
    parser.add_argument(
        "--sqlite-path",
        type=Path,
        help="Override CORP_SQLITE_PATH for this invocation.",
    )
    args = parser.parse_args()

    if args.backend:
        import os

        os.environ["CORP_DB_BACKEND"] = args.backend
    if args.sqlite_path:
        import os

        os.environ["CORP_SQLITE_PATH"] = str(args.sqlite_path)

    try:
        config = DatabaseConfig.from_env()
        initialize_database(config)
    except DatabaseConfigError as exc:
        parser.error(str(exc))
    print(f"Initialized {config.display_target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
