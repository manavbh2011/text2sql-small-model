"""Measure schema prompt lengths and input truncation for Spider."""
from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from typing import Any

from transformers import AutoTokenizer

from src.data import load_schema_map, load_spider, row_to_pair


def percentile(values: Sequence[int], fraction: float) -> int:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(fraction * len(ordered)) - 1)]


def summarize_split(
    rows: Any,
    tokenizer: Any,
    schema_map: dict[str, str],
    schema_format: str,
    max_input_length: int,
) -> dict[str, int | float]:
    prompts = []
    prefixes = []
    for row in rows:
        prompt, _ = row_to_pair(row, schema_map, schema_format)
        label = "Schema: " if schema_format == "compact" else "Structured schema: "
        prefix, separator, _schema_and_suffix = prompt.partition(label)
        if not separator:
            raise ValueError(f"Prompt for {row['db_id']} has no schema section")
        prompts.append(prompt)
        prefixes.append(prefix + label)

    full_encodings = tokenizer(prompts, add_special_tokens=True, truncation=False)
    prefix_encodings = tokenizer(prefixes, add_special_tokens=True, truncation=False)
    token_lengths = [len(ids) for ids in full_encodings["input_ids"]]
    prefix_lengths = [len(ids) for ids in prefix_encodings["input_ids"]]

    truncated = [length > max_input_length for length in token_lengths]
    fully_truncated = [
        is_truncated and prefix_length >= max_input_length
        for is_truncated, prefix_length in zip(truncated, prefix_lengths)
    ]
    return {
        "examples": len(token_lengths),
        "input_limit_tokens": max_input_length,
        "truncated_examples": sum(truncated),
        "truncated_fraction": sum(truncated) / max(1, len(truncated)),
        "schema_fully_truncated_examples": sum(fully_truncated),
        "p50_input_tokens": percentile(token_lengths, 0.50),
        "p90_input_tokens": percentile(token_lengths, 0.90),
        "p95_input_tokens": percentile(token_lengths, 0.95),
        "max_input_tokens": max(token_lengths, default=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="google-t5/t5-small")
    parser.add_argument("--max-input-length", type=int, default=512)
    parser.add_argument(
        "--schema-format",
        choices=["compact", "structured", "both"],
        default="both",
    )
    args = parser.parse_args()
    if args.max_input_length < 1:
        parser.error("--max-input-length must be positive")

    data = load_spider()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer.model_max_length = max(tokenizer.model_max_length, 100_000)
    formats = (
        ("compact", "structured")
        if args.schema_format == "both"
        else (args.schema_format,)
    )
    report = {}
    for schema_format in formats:
        schemas = load_schema_map(schema_format=schema_format)
        report[schema_format] = {
            split: summarize_split(
                rows, tokenizer, schemas, schema_format, args.max_input_length
            )
            for split, rows in data.items()
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
