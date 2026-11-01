"""Measure schema prompt lengths and input truncation for Spider."""
from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Sequence
from typing import Any

from transformers import AutoTokenizer

from src.data import (
    format_input,
    format_schema,
    load_schema_records,
    load_benchmark,
)


def percentile(values: Sequence[int], fraction: float) -> int:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def summarize_split(
    rows: Any,
    tokenizer: Any,
    schema_records: dict[str, dict[str, Any]],
    schema_format: str,
    limits: Sequence[int],
) -> dict[str, Any]:
    prompts = []
    prompt_schemas = []
    for row in rows:
        schema_record = schema_records.get(row["db_id"])
        if schema_record is None:
            raise ValueError(f"Schema is missing for database {row['db_id']!r}")
        schema = format_schema(schema_record, schema_format)
        prompt = format_input(
            row["question"],
            row["db_id"],
            {row["db_id"]: schema},
            schema_format,
        )
        label = "Schema: " if schema_format == "compact" else "Structured schema: "
        schema_start = prompt.index(label) + len(label)
        schema_end = prompt.index("\nSQL:", schema_start)
        prompts.append(prompt)
        prompt_schemas.append((schema_start, schema_end, schema_record))

    encodings = tokenizer(
        prompts,
        add_special_tokens=True,
        truncation=False,
        return_offsets_mapping=True,
    )
    token_lengths = [len(ids) for ids in encodings["input_ids"]]

    by_limit = {}
    for max_input_length in limits:
        truncated = [length > max_input_length for length in token_lengths]
        fully_truncated = 0
        examples_with_cut_references = 0
        referenced_identifiers = 0
        cut_identifiers = 0
        identifier_types = {"table": [0, 0], "column": [0, 0]}
        cut_identifier_counts: dict[str, int] = {}

        for index, row in enumerate(rows):
            schema_start, schema_end, record = prompt_schemas[index]
            offsets = encodings["offset_mapping"][index][:max_input_length]
            visible_end = max((end for start, end in offsets if end > start), default=0)
            visible_schema_end = min(max(visible_end, schema_start), schema_end)
            visible_schema = prompts[index][schema_start:visible_schema_end]
            if truncated[index] and visible_schema_end <= schema_start:
                fully_truncated += 1

            query = row["query"]
            identifiers = [
                ("table", name)
                for name in record.get(
                    "table_names_original", record.get("table_names", [])
                )
                if name
            ]
            identifiers.extend(
                ("column", name)
                for table_index, name in record.get(
                    "column_names_original", record.get("column_names", [])
                )
                if table_index >= 0 and name and name != "*"
            )
            missing = []
            for kind, name in identifiers:
                pattern = re.compile(
                    rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])",
                    re.IGNORECASE,
                )
                if not pattern.search(query):
                    continue
                referenced_identifiers += 1
                identifier_types[kind][0] += 1
                if not pattern.search(visible_schema):
                    cut_identifiers += 1
                    identifier_types[kind][1] += 1
                    identifier = f"{kind}:{name}"
                    cut_identifier_counts[identifier] = (
                        cut_identifier_counts.get(identifier, 0) + 1
                    )
                    missing.append(identifier)
            if missing:
                examples_with_cut_references += 1

        by_limit[str(max_input_length)] = {
            "input_limit_tokens": max_input_length,
            "truncated_examples": sum(truncated),
            "truncated_fraction": sum(truncated) / max(1, len(truncated)),
            "schema_fully_truncated_examples": fully_truncated,
            "examples_with_referenced_identifiers_cut": examples_with_cut_references,
            "referenced_schema_identifiers": referenced_identifiers,
            "cut_referenced_schema_identifiers": cut_identifiers,
            "cut_referenced_identifier_fraction": (
                cut_identifiers / max(1, referenced_identifiers)
            ),
            "identifier_types": {
                kind: {
                    "referenced": totals[0],
                    "cut": totals[1],
                    "cut_fraction": totals[1] / max(1, totals[0]),
                }
                for kind, totals in identifier_types.items()
            },
            "most_frequently_cut_identifiers": [
                {"identifier": identifier, "count": count}
                for identifier, count in sorted(
                    cut_identifier_counts.items(),
                    key=lambda item: item[1],
                    reverse=True,
                )[:10]
            ],
        }

    return {
        "examples": len(token_lengths),
        "p50_input_tokens": percentile(token_lengths, 0.50),
        "p90_input_tokens": percentile(token_lengths, 0.90),
        "p95_input_tokens": percentile(token_lengths, 0.95),
        "max_input_tokens": max(token_lengths, default=0),
        "by_input_limit": by_limit,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--limits", type=int, nargs="+", default=[512, 768, 1024])
    parser.add_argument(
        "--schema-format",
        choices=["compact", "structured", "both"],
        default="both",
    )
    args = parser.parse_args()
    if any(limit < 1 for limit in args.limits):
        parser.error("--limits values must be positive")

    data = load_benchmark()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.model_max_length = max(tokenizer.model_max_length, 100_000)
    formats = (
        ("compact", "structured")
        if args.schema_format == "both"
        else (args.schema_format,)
    )
    report = {}
    for schema_format in formats:
        records = load_schema_records()
        report[schema_format] = {
            split: summarize_split(
                rows, tokenizer, records, schema_format, args.limits
            )
            for split, rows in data.items()
        }
    report["identifier_matching_note"] = (
        "Gold-query identifier detection is lexical and case-insensitive. "
        "Duplicate column names may be counted more than once; use this as a "
        "truncation diagnostic, not a parsed SQL dependency analysis."
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
