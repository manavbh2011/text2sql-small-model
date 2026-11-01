"""Dataset, model loading, and Spider schema formatting helpers."""
from __future__ import annotations

import json
import os
import warnings
from functools import lru_cache
from typing import Any

import torch
from datasets import load_dataset
from transformers import (
    AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer,
)

DATASET_NAME = os.environ.get("TEXT2SQL_DATASET", "xlangai/spider")
TABLES_PATH = os.environ.get("SPIDER_TABLES_PATH", "data/raw/tables.json")


@lru_cache(maxsize=1)
def load_schema_records(path: str = TABLES_PATH) -> dict[str, dict[str, Any]]:
    """Return Spider schema records indexed by database ID."""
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

    return {record["db_id"]: record for record in records}


def format_schema(record: dict[str, Any], schema_format: str = "compact") -> str:
    """Format a Spider schema with compact or key/foreign-key structure."""
    table_names = record.get("table_names_original", record.get("table_names", []))
    column_names = record.get("column_names_original", record.get("column_names", []))
    columns_by_table: dict[int, list[tuple[int, str]]] = {
        index: [] for index in range(len(table_names))
    }
    column_locations: dict[int, str] = {}
    for column_index, (table_index, column_name) in enumerate(column_names):
        if table_index < 0 or table_index >= len(table_names):
            continue
        table_name = table_names[table_index]
        columns_by_table[table_index].append((column_index, column_name))
        column_locations[column_index] = f"{table_name}.{column_name}"

    if schema_format == "compact":
        return "; ".join(
            f"{table_name} ({', '.join(name for _, name in columns_by_table[index])})"
            for index, table_name in enumerate(table_names)
        )
    if schema_format != "structured":
        raise ValueError(f"Unknown schema format: {schema_format}")

    primary_keys = set(record.get("primary_keys", []))
    table_parts = []
    for index, table_name in enumerate(table_names):
        columns = [
            f"{name} [PK]" if column_index in primary_keys else name
            for column_index, name in columns_by_table[index]
        ]
        table_parts.append(f"{table_name} ({', '.join(columns)})")

    foreign_keys = [
        f"{column_locations[source]} -> {column_locations[target]}"
        for source, target in record.get("foreign_keys", [])
        if source in column_locations and target in column_locations
    ]
    schema = "; ".join(table_parts)
    if foreign_keys:
        schema = "Foreign keys: " + "; ".join(foreign_keys) + "\n" + schema
    return schema


@lru_cache(maxsize=4)
def load_schema_map(
    path: str = TABLES_PATH, schema_format: str = "compact"
) -> dict[str, str]:
    """Return db_id -> formatted schema, or {} if unavailable."""
    return {
        db_id: format_schema(record, schema_format)
        for db_id, record in load_schema_records(path).items()
    }


def load_model(name: str):
    """Return (tokenizer, model, is_decoder_only) for a T5-style or causal LM."""
    tokenizer = AutoTokenizer.from_pretrained(name)
    if AutoConfig.from_pretrained(name).is_encoder_decoder:
        return tokenizer, AutoModelForSeq2SeqLM.from_pretrained(name), False
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # ponytail: pure bf16 weights and optimizer state so full fine-tuning fits in 16 GB; use LoRA or fp32 master weights if quality suffers.
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
    return tokenizer, model, True


def load_spider():
    """Load Spider from Hugging Face. Expected splits: train, validation."""
    return load_dataset(DATASET_NAME)


def format_input(
    question: str,
    db_id: str,
    schema_map: dict[str, str],
    schema_format: str = "compact",
) -> str:
    schema = schema_map.get(db_id)
    if schema:
        schema_label = "Schema" if schema_format == "compact" else "Structured schema"
        return (
            "text-to-sql: Generate a SQL query for the English question using "
            "the database schema. Return only the SQL query.\n"
            f"Question: {question}\n"
            f"Database: {db_id}\n"
            f"{schema_label}: {schema}\n"
            "SQL:"
        )
    return (
        "text-to-sql: Generate a SQL query for the English question. "
        "Return only the SQL query.\n"
        f"Question: {question}\n"
        f"Database: {db_id}\n"
        "SQL:"
    )


def row_to_pair(
    row: dict[str, Any],
    schema_map: dict[str, str],
    schema_format: str = "compact",
) -> tuple[str, str]:
    return (
        format_input(row["question"], row["db_id"], schema_map, schema_format),
        row["query"],
    )
