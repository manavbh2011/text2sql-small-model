"""Sample a SynSQL-2.5M training subset in the BIRD row format used by src.train."""
from __future__ import annotations

import argparse
import json
import random

import ijson

from src.data import load_benchmark


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/raw/synsql/data.json")
    parser.add_argument("--tables", default="data/raw/synsql/tables.json")
    parser.add_argument("--size", type=int, default=30000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-rows", default="data/raw/synsql/train_30k.json")
    parser.add_argument("--output-tables", default="data/raw/synsql/tables_30k.json")
    args = parser.parse_args()

    dev_questions = {
        row["question"].strip().lower()
        for name in ("spider", "bird")
        for row in load_benchmark(name)["validation"]
    }
    rng = random.Random(args.seed)
    sample, seen = [], 0
    with open(args.data, "rb") as f:
        for item in ijson.items(f, "item"):
            if not item.get("sql") or item["question"].strip().lower() in dev_questions:
                continue
            row = {
                "db_id": item["db_id"],
                "question": item["question"],
                "evidence": item.get("external_knowledge") or "",
                "query": item["sql"],
                "difficulty": item.get("sql_complexity", ""),
                "cot": item.get("cot") or "",
            }
            seen += 1
            if len(sample) < args.size:
                sample.append(row)
            elif (slot := rng.randrange(seen)) < args.size:
                sample[slot] = row
    rng.shuffle(sample)

    db_ids = {row["db_id"] for row in sample}
    with open(args.tables, encoding="utf-8") as f:
        tables = [record for record in json.load(f) if record["db_id"] in db_ids]
    with open(args.output_rows, "w", encoding="utf-8") as f:
        json.dump(sample, f)
    with open(args.output_tables, "w", encoding="utf-8") as f:
        json.dump(tables, f)
    print(f"Sampled {len(sample)} of {seen} rows from {len(db_ids)} databases")


if __name__ == "__main__":
    main()
