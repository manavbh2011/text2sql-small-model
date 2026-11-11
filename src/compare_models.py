"""Evaluate multiple Text-to-SQL models with identical settings and summarize them."""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from src.data import BENCHMARKS, SCHEMA_FORMATS
from src.format_spider_official_eval import read_examples, write_official_files


def model_slug(model: str) -> str:
    slug = re.sub(
        r"[^A-Za-z0-9._-]+",
        "-",
        Path(model.strip().rstrip("/")).name,
    ).strip("-")
    if not slug:
        raise ValueError(f"Cannot create a result name from model {model!r}")
    return slug


def parse_official_scores(output: str) -> tuple[float, float]:
    scores: dict[str, float] = {}
    for metric in ("execution", "exact match"):
        matches = re.findall(
            rf"^{re.escape(metric)}\s+((?:\d+(?:\.\d+)?\s+){{4}}\d+(?:\.\d+)?)\s*$",
            output,
            flags=re.MULTILINE,
        )
        if not matches:
            raise ValueError(f"Official evaluator output has no {metric!r} score")
        scores[metric] = float(matches[-1].split()[-1])
    return scores["execution"], scores["exact match"]


def load_run_metadata(model: str) -> dict[str, Any]:
    metadata_path = Path(model) / "run_metadata.json"
    if not metadata_path.is_file():
        return {}
    with metadata_path.open(encoding="utf-8") as metadata_file:
        metadata = json.load(metadata_file)
    if not isinstance(metadata, dict):
        raise ValueError(f"Training metadata must be a JSON object: {metadata_path}")
    return metadata


def run_command(command: list[str], log_path: Path, cwd: Path) -> str:
    with log_path.open("w", encoding="utf-8") as log_file:
        subprocess.run(
            command,
            cwd=cwd,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            check=True,
            text=True,
        )
    return log_path.read_text(encoding="utf-8", errors="replace")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model IDs or local checkpoint directories to compare",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/model_comparison")
    )
    parser.add_argument("--benchmark", choices=BENCHMARKS, default="spider")
    parser.add_argument(
        "--split", choices=["train", "validation"], default="validation"
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-input-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--schema-format", choices=SCHEMA_FORMATS, default="compact"
    )
    parser.add_argument("--database-dir", type=Path)
    parser.add_argument(
        "--official-evaluator",
        type=Path,
        help="Path to the pinned Spider test-suite evaluation.py",
    )
    parser.add_argument(
        "--official-database-dir",
        type=Path,
        help="Spider test-suite database root, containing <db_id> directories",
    )
    parser.add_argument(
        "--tables", type=Path, default=Path("data/raw/tables.json")
    )
    args = parser.parse_args()

    if args.limit < 0:
        parser.error("--limit cannot be negative")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.max_input_length < 1 or args.max_new_tokens < 1:
        parser.error("input and generation token limits must be positive")
    if bool(args.official_evaluator) != bool(args.official_database_dir):
        parser.error(
            "--official-evaluator and --official-database-dir must be supplied together"
        )
    if args.official_evaluator and args.benchmark != "spider":
        parser.error("--official-evaluator is the Spider test-suite evaluator")
    if args.official_evaluator and not args.tables.is_file():
        parser.error(f"Schema table file does not exist: {args.tables}")

    slugs = [model_slug(model) for model in args.models]
    if len(set(slugs)) != len(slugs):
        parser.error("Model names resolve to duplicate output names")

    root = Path(__file__).resolve().parent.parent
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: list[dict[str, Any]] = []

    for model, slug in zip(args.models, slugs):
        model_dir = output_dir / slug
        model_dir.mkdir(parents=True, exist_ok=True)
        evaluation_path = model_dir / "evaluation.json"
        evaluate_command = [
            sys.executable,
            "-m",
            "src.evaluate",
            "--model",
            model,
            "--benchmark",
            args.benchmark,
            "--split",
            args.split,
            "--limit",
            str(args.limit),
            "--batch-size",
            str(args.batch_size),
            "--max-input-length",
            str(args.max_input_length),
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--schema-format",
            args.schema_format,
            "--output",
            str(evaluation_path),
        ]
        if args.database_dir:
            evaluate_command.extend(
                ["--database-dir", str(args.database_dir.resolve())]
            )
        run_command(
            evaluate_command,
            model_dir / "evaluation.log",
            root,
        )

        with evaluation_path.open(encoding="utf-8") as evaluation_file:
            metrics = json.load(evaluation_file)
        if metrics.get("n_examples") != len(metrics.get("examples", [])):
            raise ValueError(f"Incomplete evaluation output for model {model!r}")

        record: dict[str, Any] = {
            "model": model,
            "model_slug": slug,
            "benchmark": args.benchmark,
            "split": metrics["split"],
            "n_examples": metrics["n_examples"],
            "max_input_length": metrics["max_input_length"],
            "max_new_tokens": metrics["max_new_tokens"],
            "schema_format": metrics["schema_format"],
            "parameter_count": metrics["parameter_count"],
            "model_size_bytes_in_memory": metrics["model_size_bytes_in_memory"],
            "inference_device": metrics["inference_device"],
            "mean_generation_seconds_per_example": (
                metrics["mean_generation_seconds_per_example"]
            ),
            "strict_sql_string_match": metrics["exact_match_accuracy"],
            "sqlite_execution_accuracy": metrics.get("execution_accuracy"),
            "execution_matches": metrics.get("execution_matches"),
            "set_execution_accuracy": metrics.get("set_execution_accuracy"),
            "evaluation_result": str(evaluation_path),
        }
        training_metadata = load_run_metadata(model)
        record.update(
            {
                "training_examples": training_metadata.get("training_examples"),
                "training_seconds": training_metadata.get("training_seconds"),
                "training_device": training_metadata.get("device"),
                "learning_rate": training_metadata.get("learning_rate"),
                "training_epochs_completed": (
                    training_metadata.get("train_metrics", {}).get("epoch")
                ),
                "best_validation_loss": training_metadata.get("best_eval_loss"),
                "best_checkpoint": training_metadata.get("best_checkpoint"),
            }
        )

        if args.official_evaluator:
            official_dir = model_dir / "official"
            official_dir.mkdir(parents=True, exist_ok=True)
            examples = read_examples(evaluation_path)
            gold_path = official_dir / "gold.txt"
            predictions_path = official_dir / "predictions.txt"
            write_official_files(examples, official_dir)
            output = run_command(
                [
                    sys.executable,
                    str(args.official_evaluator.resolve()),
                    "--gold",
                    str(gold_path),
                    "--pred",
                    str(predictions_path),
                    "--db",
                    str(args.official_database_dir.resolve()),
                    "--table",
                    str(args.tables.resolve()),
                    "--etype",
                    "all",
                ],
                official_dir / "evaluation.log",
                root,
            )
            tsa, exact_set_match = parse_official_scores(output)
            record["official_test_suite_accuracy"] = tsa
            record["official_exact_set_match"] = exact_set_match
            record["official_evaluation_log"] = str(
                official_dir / "evaluation.log"
            )

        summary.append(record)
        print(
            f"Evaluated {model}: {metrics['n_examples']} examples, "
            f"SQLite execution={metrics.get('execution_accuracy')}, "
            f"TSA={record.get('official_test_suite_accuracy')}"
        )

    summary_path = output_dir / "comparison.json"
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2)
    csv_path = output_dir / "comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Comparison JSON: {summary_path}")
    print(f"Comparison CSV: {csv_path}")


if __name__ == "__main__":
    main()
