"""Generate predictions and report exact match, parse validity, and latency."""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import sqlite3
import sqlparse
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from src.data import load_schema_map, load_spider, row_to_pair
from src.execution import find_database, run_read_only_query, results_match


def normalize_sql(sql: str) -> str:
    sql = sql.strip().rstrip(";")
    sql = re.sub(r"\s+", " ", sql)
    return sql.lower()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="google-t5/t5-small")
    parser.add_argument("--split", default="validation", choices=["train", "validation"])
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-input-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--database-dir",
        default=None,
        help="Spider database root (contains <db_id>/<db_id>.sqlite) for execution scoring",
    )
    parser.add_argument("--execution-timeout", type=float, default=5.0)
    args = parser.parse_args()

    data = load_spider()[args.split]
    if args.limit:
        data = data.select(range(min(args.limit, len(data))))
    if args.execution_timeout <= 0:
        parser.error("--execution-timeout must be positive")

    schemas = load_schema_map()
    databases = {}
    if args.database_dir:
        for db_id in set(data["db_id"]):
            databases[db_id] = find_database(args.database_dir, db_id)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    model.to(device)
    model.eval()

    predictions, references = [], []
    durations = []
    batch_size = max(1, args.batch_size)
    for start in tqdm(range(0, len(data), batch_size), desc="Generating"):
        rows = [data[i] for i in range(start, min(start + batch_size, len(data)))]
        inputs = [row_to_pair(row, schemas)[0] for row in rows]
        references.extend([row["query"] for row in rows])
        encoded = tokenizer(inputs, return_tensors="pt", padding=True,
                            truncation=True, max_length=args.max_input_length)
        encoded = {k: v.to(device) for k, v in encoded.items()}
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            generated = model.generate(**encoded, max_new_tokens=args.max_new_tokens)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        durations.append((time.perf_counter() - t0) / len(rows))
        predictions.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))

    exact = [normalize_sql(p) == normalize_sql(r) for p, r in zip(predictions, references)]
    valid = [bool(sqlparse.parse(p)) and bool(sqlparse.parse(p)[0].tokens) for p in predictions]
    execution_matches = []
    prediction_execution_errors = 0
    reference_execution_errors = 0
    example_results = []
    for index, (prediction, reference) in enumerate(zip(predictions, references)):
        example_result = {
            "question": data[index]["question"],
            "db_id": data[index]["db_id"],
            "prediction": prediction,
            "reference": reference,
            "exact_match": exact[index],
            "parse_nonempty": valid[index],
        }
        if args.database_dir:
            database = databases[data[index]["db_id"]]
            try:
                prediction_rows = run_read_only_query(
                    database, prediction, args.execution_timeout
                )
                prediction_error = None
            except sqlite3.Error as exc:
                prediction_rows = None
                prediction_error = str(exc)
                prediction_execution_errors += 1
            try:
                reference_rows = run_read_only_query(
                    database, reference, args.execution_timeout
                )
                reference_error = None
            except sqlite3.Error as exc:
                reference_rows = None
                reference_error = str(exc)
                reference_execution_errors += 1
            execution_match = (
                prediction_rows is not None
                and reference_rows is not None
                and results_match(
                    prediction_rows, reference_rows, prediction, reference
                )
            )
            execution_matches.append(execution_match)
            example_result["execution_match"] = execution_match
            if prediction_error:
                example_result["prediction_execution_error"] = prediction_error
            if reference_error:
                example_result["reference_execution_error"] = reference_error
        example_results.append(example_result)

    results = {
        "model": args.model,
        "split": args.split,
        "n_examples": len(references),
        "exact_match_accuracy": sum(exact) / max(1, len(exact)),
        "sqlparse_nonempty_rate": sum(valid) / max(1, len(valid)),
        "mean_generation_seconds_per_example": sum(durations) / max(1, len(durations)),
        "schema_file_loaded": bool(schemas),
        "execution_accuracy": (
            sum(execution_matches) / max(1, len(execution_matches))
            if args.database_dir else None
        ),
        "execution_matches": sum(execution_matches) if args.database_dir else None,
        "prediction_execution_errors": (
            prediction_execution_errors if args.database_dir else None
        ),
        "reference_execution_errors": (
            reference_execution_errors if args.database_dir else None
        ),
        "database_dir": args.database_dir,
        "note": (
            "Exact match is strict. sqlparse nonempty rate is not full SQL "
            "validation. Execution accuracy compares SQLite results; it is "
            "available only when --database-dir is provided."
        ),
        "examples": example_results,
    }
    output = args.output or f"results/{args.split}_evaluation.json"
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps({k: v for k, v in results.items() if k != "examples"}, indent=2))
    print(f"Detailed results written to {output}")


if __name__ == "__main__":
    main()
