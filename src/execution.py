"""Read-only SQLite execution helpers for Spider evaluation."""
from __future__ import annotations

import re
import sqlite3
import time
from collections import Counter
from contextlib import closing
from pathlib import Path
from urllib.parse import quote


def find_database(database_dir: str, db_id: str) -> Path:
    """Find a Spider database in its standard extracted directory layout."""
    root = Path(database_dir)
    candidates = (
        root / db_id / f"{db_id}.sqlite",
        root / f"{db_id}.sqlite",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    expected = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"SQLite database for {db_id!r} not found; tried: {expected}")


def _authorize_read_only(action: int, _arg1: str | None, _arg2: str | None,
                         _database: str | None, _source: str | None) -> int:
    permitted = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
    }
    if hasattr(sqlite3, "SQLITE_RECURSIVE"):
        permitted.add(sqlite3.SQLITE_RECURSIVE)
    return sqlite3.SQLITE_OK if action in permitted else sqlite3.SQLITE_DENY


def run_read_only_query(
    database: Path, query: str, timeout_seconds: float = 5.0
) -> tuple[tuple[object, ...], ...]:
    """Execute one SELECT query against a read-only SQLite connection."""
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be positive")
    uri = f"{database.resolve().as_uri()}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.set_authorizer(_authorize_read_only)
        started = time.monotonic()
        connection.set_progress_handler(
            lambda: int(time.monotonic() - started > timeout_seconds),
            10_000,
        )
        try:
            cursor = connection.execute(query)
            return tuple(tuple(row) for row in cursor.fetchall())
        finally:
            connection.set_progress_handler(None, 0)


def results_match(
    prediction_rows: tuple[tuple[object, ...], ...],
    reference_rows: tuple[tuple[object, ...], ...],
    prediction: str,
    reference: str,
) -> bool:
    """Compare unordered SQL results as multisets and ordered results in order."""
    has_order_by = re.compile(r"\border\s+by\b", re.IGNORECASE)
    if has_order_by.search(prediction) or has_order_by.search(reference):
        return prediction_rows == reference_rows
    return Counter(prediction_rows) == Counter(reference_rows)
