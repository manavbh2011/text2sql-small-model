"""Generate predictions and report exact match, parse validity, and latency."""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import time
import sqlite3
import sqlparse
import torch
from tqdm import tqdm
from src.data import (
    BENCHMARKS, SCHEMA_FORMATS, EXECUTION_TIMEOUTS, TABLES_PATHS, load_benchmark, load_model,
    load_schema_map, load_schema_records, row_to_pair,
)
from src.execution import execution_outcome, find_database, run_read_only_query


def normalize_sql(sql: str) -> str:
    sql = sql.strip().rstrip(";")
    sql = re.sub(r"\s+", " ", sql)
    return sql.lower()


def score_predictions(rows, predictions, databases=None, timeout=5.0):
    """Score predictions against rows' reference SQL; return (metrics, per-example results)."""
    references = [row["query"] for row in rows]
    exact = [normalize_sql(p) == normalize_sql(r) for p, r in zip(predictions, references)]
    valid = [bool(sqlparse.parse(p)) and bool(sqlparse.parse(p)[0].tokens) for p in predictions]
    execution_matches = []
    set_matches = []
    prediction_execution_errors = 0
    reference_execution_errors = 0
    execution_mismatches = 0
    execution_denominator = 0
    prediction_execution_errors_on_valid_references = 0
    example_results = []
    for index, (prediction, reference) in enumerate(zip(predictions, references)):
        example_result = {
            "question": rows[index]["question"],
            "db_id": rows[index]["db_id"],
            "prediction": prediction,
            "reference": reference,
            "exact_match": exact[index],
            "parse_nonempty": valid[index],
        }
        if rows[index].get("evidence"):
            example_result["evidence"] = rows[index]["evidence"]
        if databases:
            database = databases[rows[index]["db_id"]]
            try:
                prediction_rows = run_read_only_query(
                    database, prediction, timeout
                )
                prediction_error = None
            except sqlite3.Error as exc:
                prediction_rows = None
                prediction_error = str(exc)
                prediction_execution_errors += 1
            try:
                reference_rows = run_read_only_query(
                    database, reference, timeout
                )
                reference_error = None
            except sqlite3.Error as exc:
                reference_rows = None
                reference_error = str(exc)
            outcome = execution_outcome(
                prediction_rows, reference_rows, reference
            )
            if outcome == "reference_error":
                reference_execution_errors += 1
            else:
                execution_denominator += 1
                # BIRD's official execution accuracy: same set of rows, order ignored.
                set_match = prediction_rows is not None and set(prediction_rows) == set(reference_rows)
                set_matches.append(set_match)
                example_result["set_execution_match"] = set_match
                if outcome == "match":
                    execution_matches.append(True)
                elif outcome == "prediction_error":
                    execution_matches.append(False)
                    prediction_execution_errors_on_valid_references += 1
                else:
                    execution_matches.append(False)
                    execution_mismatches += 1
            execution_match = outcome == "match"
            example_result["execution_match"] = execution_match
            example_result["execution_status"] = outcome
            if prediction_error:
                example_result["prediction_execution_error"] = prediction_error
            if reference_error:
                example_result["reference_execution_error"] = reference_error
        example_results.append(example_result)

    metrics = {
        "exact_match_accuracy": sum(exact) / max(1, len(exact)),
        "sqlparse_nonempty_rate": sum(valid) / max(1, len(valid)),
        "execution_accuracy": (
            sum(execution_matches) / execution_denominator
            if databases and execution_denominator else None
        ),
        "execution_matches": sum(execution_matches) if databases else None,
        "set_execution_accuracy": (
            sum(set_matches) / execution_denominator
            if databases and execution_denominator else None
        ),
        "execution_denominator": (
            execution_denominator if databases else None
        ),
        "execution_mismatches": (
            execution_mismatches if databases else None
        ),
        "prediction_execution_errors": (
            prediction_execution_errors if databases else None
        ),
        "prediction_execution_errors_on_valid_references": (
            prediction_execution_errors_on_valid_references
            if databases else None
        ),
        "reference_execution_errors": (
            reference_execution_errors if databases else None
        ),
    }
    return metrics, example_results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--benchmark", choices=BENCHMARKS, default="spider")
    parser.add_argument("--split", default="validation", choices=["train", "validation"])
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-input-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--schema-format", choices=SCHEMA_FORMATS, default="compact"
    )
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--database-dir",
        default=None,
        help="Spider database root (contains <db_id>/<db_id>.sqlite) for execution scoring",
    )
    parser.add_argument(
        "--execution-timeout", type=float, default=None,
        help="Seconds per query; defaults to 5 for Spider and 30 for BIRD",
    )
    parser.add_argument(
        "--schema-constrained", action="store_true",
        help="only let the model write table and column names that exist (src.constrained)",
    )
    args = parser.parse_args()
    if args.execution_timeout is None:
        args.execution_timeout = EXECUTION_TIMEOUTS[args.benchmark]

    data = load_benchmark(args.benchmark)[args.split]
    if args.limit:
        data = data.select(range(min(args.limit, len(data))))
    if args.execution_timeout <= 0:
        parser.error("--execution-timeout must be positive")

    schemas = load_schema_map(TABLES_PATHS[args.benchmark], args.schema_format)
    databases = {}
    if args.database_dir:
        for db_id in set(data["db_id"]):
            databases[db_id] = find_database(args.database_dir, db_id)

    tokenizer, model, decoder_only = load_model(args.model)
    if decoder_only:
        tokenizer.padding_side = "left"
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    model.eval()
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    model_size_bytes = sum(
        parameter.numel() * parameter.element_size()
        for parameter in model.parameters()
    )

    checkers = {}
    if args.schema_constrained:
        from src.constrained import SchemaChecker
        from src.sql_repair import Schema
        records = load_schema_records(TABLES_PATHS[args.benchmark])
        checkers = {db: SchemaChecker(Schema.from_record(records[db])) for db in set(data["db_id"])}
    interventions = 0

    predictions, references = [], []
    durations = []
    batch_size = max(1, args.batch_size)
    for start in tqdm(range(0, len(data), batch_size), desc="Generating"):
        rows = [data[i] for i in range(start, min(start + batch_size, len(data)))]
        inputs = [
            row_to_pair(row, schemas, args.schema_format)[0] for row in rows
        ]
        references.extend([row["query"] for row in rows])
        encoded = tokenizer(inputs, return_tensors="pt", padding=True,
                            truncation=True, max_length=args.max_input_length)
        encoded = {k: v.to(device) for k, v in encoded.items()}
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        processors = None
        if checkers:
            from transformers import LogitsProcessorList
            from src.constrained import SchemaConstraintProcessor
            constraint = SchemaConstraintProcessor(
                tokenizer, [checkers[row["db_id"]] for row in rows], encoded["input_ids"].shape[1])
            processors = LogitsProcessorList([constraint])
        with torch.no_grad():
            generated = model.generate(
                **encoded, max_new_tokens=args.max_new_tokens, do_sample=False,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                logits_processor=processors,
            )
        if checkers:
            interventions += constraint.interventions
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        durations.append((time.perf_counter() - t0) / len(rows))
        if decoder_only:
            generated = generated[:, encoded["input_ids"].shape[1]:]
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        if decoder_only:
            # Spider SQL is one line; an untuned model keeps writing past it.
            decoded = [text.strip().split("\n")[0] for text in decoded]
        predictions.extend(decoded)

    metrics, example_results = score_predictions(
        data, predictions, databases or None, args.execution_timeout
    )
    results = {
        "model": args.model,
        "benchmark": args.benchmark,
        "parameter_count": parameter_count,
        "model_size_bytes_in_memory": model_size_bytes,
        "split": args.split,
        "n_examples": len(references),
        "batch_size": batch_size,
        "max_input_length": args.max_input_length,
        "max_new_tokens": args.max_new_tokens,
        "schema_format": args.schema_format,
        "schema_constrained": args.schema_constrained,
        "constraint_interventions": interventions if args.schema_constrained else None,
        "mean_generation_seconds_per_example": sum(durations) / max(1, len(durations)),
        "schema_file_loaded": bool(schemas),
        **metrics,
        "database_dir": args.database_dir,
        "execution_comparison_method": (
            "SQLite result multiset; preserves row order when reference has ORDER BY. "
            "set_execution_accuracy ignores order and duplicates (BIRD's official metric)"
            if args.database_dir else None
        ),
        "inference_device": str(device),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "note": (
            "Exact match is strict. sqlparse nonempty rate is not full SQL "
            "validation. Execution accuracy compares SQLite result multisets, "
            "preserving order when the reference has ORDER BY. It does not align "
            "projected columns like Spider's official evaluator and is not the "
            "official test-suite metric."
        ),
        "examples": example_results,
    }
    training_metadata_path = os.path.join(args.model, "run_metadata.json")
    if os.path.isfile(training_metadata_path):
        with open(training_metadata_path, encoding="utf-8") as metadata_file:
            results["training_run"] = json.load(metadata_file)
    prefix = "" if args.benchmark == "spider" else f"{args.benchmark}_"
    output = args.output or f"results/{prefix}{args.split}_evaluation.json"
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: v for k, v in results.items() if k != "examples"}, indent=2))
    print(f"Detailed results written to {output}")


if __name__ == "__main__":
    main()
