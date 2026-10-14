"""Dataset loading and Spider schema formatting helpers."""
from __future__ import annotations

import json
import os
import warnings
from functools import lru_cache
from typing import Any

from datasets import load_dataset

DATASET_NAME = os.environ.get("TEXT2SQL_DATASET", "xlangai/spider")
TABLES_PATH = os.environ.get("SPIDER_TABLES_PATH", "data/raw/tables.json")


@lru_cache(maxsize=1)
def load_schema_map(path: str = TABLES_PATH) -> dict[str, str]:
    """Return db_id -> compact human-readable schema, or {} if unavailable."""
    if not os.path.exists(path):
        warnings.warn(
            f"Spider schemas not found at {path!r}. Prompts will omit schemas. "
            "Download the official Spider archive and place its tables.json "
            "at this path.",
            RuntimeWarning,
            stacklevel=2,
        )
        return {}
    with open(path, encoding="utf-8") as f:
        try:
            records = json.load(f)
        except json.JSONDecodeError as exc:
            warnings.warn(
                f"Could not parse Spider schemas at {path!r}: {exc}. "
                "Prompts will omit schemas. Download the official Spider archive "
                "and place its tables.json at this path.",
                RuntimeWarning,
                stacklevel=2,
            )
            return {}

    schemas: dict[str, str] = {}
    for db in records:
        table_names = db.get("table_names_original", db.get("table_names", []))
        column_names = db.get("column_names_original", db.get("column_names", []))
        columns_by_table: dict[int, list[str]] = {i: [] for i in range(len(table_names))}
        for table_idx, column_name in column_names:
            if table_idx >= 0 and table_idx < len(table_names):
                columns_by_table[table_idx].append(column_name)
        pieces = []
        for idx, table_name in enumerate(table_names):
            cols = ", ".join(columns_by_table.get(idx, []))
            pieces.append(f"{table_name} ({cols})")
        schemas[db["db_id"]] = "; ".join(pieces)
    return schemas


def load_spider():
    """Load Spider from Hugging Face. Expected splits: train, validation."""
    return load_dataset(DATASET_NAME)


def format_input(question: str, db_id: str, schema_map: dict[str, str]) -> str:
    schema = schema_map.get(db_id)
    if schema:
        return (
            "text-to-sql: Generate a SQL query for the English question using "
            "the database schema. Return only the SQL query.\n"
            f"Question: {question}\n"
            f"Database: {db_id}\n"
            f"Schema: {schema}\n"
            "SQL:"
        )
    return (
        "text-to-sql: Generate a SQL query for the English question. "
        "Return only the SQL query.\n"
        f"Question: {question}\n"
        f"Database: {db_id}\n"
        "SQL:"
    )


def row_to_pair(row: dict[str, Any], schema_map: dict[str, str]) -> tuple[str, str]:
    return format_input(row["question"], row["db_id"], schema_map), row["query"]
