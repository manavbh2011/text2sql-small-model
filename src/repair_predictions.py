"""Apply deterministic SQL repairs to a saved BIRD evaluation result and re-score it.

Example:
    python -m src.repair_predictions \
        --results results/bird_qwen3.5-0.8b-lora-values-synsql30k_validation.json \
        --output results/bird_values-synsql30k_repaired_validation.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from src.data import DATABASE_DIRS, EXECUTION_TIMEOUTS, TABLES_PATHS, load_benchmark, load_schema_records
from src.evaluate import score_predictions
from src.execution import find_database
from src.sql_repair import Schema, repair_sql


def _repair(job):
    sql, record, database, timeout, columns, values = job
    result = repair_sql(sql, Schema.from_record(record), database, timeout, columns, values)
    return result.sql, result.repairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, help="result JSON from src.evaluate")
    parser.add_argument("--output", required=True)
    parser.add_argument("--no-columns", action="store_true", help="skip alias and column-name repair")
    parser.add_argument("--no-values", action="store_true", help="skip value snapping")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    with open(args.results, encoding="utf-8") as f:
        saved = json.load(f)
    rows = list(load_benchmark("bird")["validation"])
    if [r["question"] for r in rows] != [e["question"] for e in saved["examples"]]:
        raise SystemExit("result file does not match the BIRD dev order")
    records = load_schema_records(TABLES_PATHS["bird"])
    databases = {db: find_database(DATABASE_DIRS["bird"], db) for db in {r["db_id"] for r in rows}}
    timeout = EXECUTION_TIMEOUTS["bird"]

    jobs = [(e["prediction"], records[r["db_id"]], databases[r["db_id"]], timeout,
             not args.no_columns, not args.no_values) for e, r in zip(saved["examples"], rows)]
    with ProcessPoolExecutor(args.workers) as pool:
        repaired = list(pool.map(_repair, jobs, chunksize=8))

    predictions = [sql for sql, _ in repaired]
    metrics, examples = score_predictions(rows, predictions, databases, timeout)
    flips = Counter()
    kinds = Counter()
    for before, after, (_, repairs) in zip(saved["examples"], examples, repaired):
        after["original_prediction"] = before["prediction"]
        after["repairs"] = repairs
        if repairs:
            kinds.update(r.split()[0] for r in repairs)
            flips[(bool(before.get("set_execution_match")), bool(after.get("set_execution_match")))] += 1
    summary = {
        "source_results": args.results,
        "repairs_applied": {"columns": not args.no_columns, "values": not args.no_values},
        "changed_predictions": sum(1 for _, r in repaired if r),
        "repair_counts": dict(kinds),
        "wrong_to_right": flips[(False, True)],
        "right_to_wrong": flips[(True, False)],
        "unchanged_correctness": flips[(True, True)] + flips[(False, False)],
        "baseline_set_execution_accuracy": saved.get("set_execution_accuracy"),
        **metrics,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({**summary, "examples": examples}, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
