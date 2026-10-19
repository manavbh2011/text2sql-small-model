"""Convert this project's evaluation JSON to Spider evaluator input files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def read_examples(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as result_file:
        results = json.load(result_file)
    examples = results.get("examples") if isinstance(results, dict) else None
    if not isinstance(examples, list) or not examples:
        raise ValueError(f"{path} must contain a non-empty 'examples' list")

    for index, example in enumerate(examples):
        if not isinstance(example, dict):
            raise ValueError(f"Example {index} must be an object")
        for field in ("reference", "prediction", "db_id"):
            value = example.get(field)
            if not isinstance(value, str) or any(char in value for char in "\t\r\n"):
                raise ValueError(
                    f"Example {index} has an invalid {field!r} value: {value!r}"
                )
    return examples


def write_official_files(examples: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    gold_path = output_dir / "gold.txt"
    predictions_path = output_dir / "predictions.txt"

    gold_path.write_text(
        "".join(
            f"{example['reference']}\t{example['db_id']}\n"
            for example in examples
        ),
        encoding="utf-8",
    )
    predictions_path.write_text(
        "".join(f"{example['prediction']}\n" for example in examples),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/spider_official")
    )
    args = parser.parse_args()

    examples = read_examples(args.results)
    write_official_files(examples, args.output_dir)
    print(f"Wrote {len(examples)} aligned examples to {args.output_dir}")


if __name__ == "__main__":
    main()
