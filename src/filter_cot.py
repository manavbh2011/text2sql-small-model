"""Keep chain-of-thought training rows whose final SQL returns the same rows as the reference."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

from src.data import final_sql
from src.execution import find_database, run_read_only_query


def check(args) -> tuple[str, str]:
    row, database_dir, timeout = args
    sql = final_sql(row["cot"])
    if not sql:
        return "no_sql", ""
    database = find_database(database_dir, row["db_id"])
    try:
        reference = run_read_only_query(database, row["SQL"], timeout)
    except Exception as error:
        return "reference_error", f"{type(error).__name__}: {str(error)[:80]}"
    try:
        prediction = run_read_only_query(database, sql, timeout)
    except Exception as error:
        return "cot_error", f"{type(error).__name__}: {str(error)[:80]}"
    return ("match" if set(prediction) == set(reference) else "mismatch"), ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--database-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as f:
        rows = json.load(f)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(
            check, [(row, args.database_dir, args.timeout) for row in rows], chunksize=16
        ))
    kept = [row for row, (outcome, _) in zip(rows, results) if outcome == "match"]
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(kept, f)
    print(f"Kept {len(kept)} of {len(rows)}: {dict(Counter(o for o, _ in results))}")
    for (outcome, reason), count in Counter(r for r in results if r[1]).most_common(10):
        print(f"  {count:5d} {outcome}: {reason}")


if __name__ == "__main__":
    main()
