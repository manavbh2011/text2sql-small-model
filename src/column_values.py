"""Collect two distinct non-null example values per column, saved next to tables.json."""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import time

from src.data import load_schema_records, values_path


def sample_values(database: str, record: dict) -> list[list]:
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    connection.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
    tables = record["table_names_original"]
    values = []
    for table_index, column in record["column_names_original"]:
        if table_index < 0:
            values.append([])
            continue
        deadline = time.time() + 10
        connection.set_progress_handler(lambda: time.time() > deadline, 10000)
        try:
            rows = connection.execute(
                f'SELECT DISTINCT "{column}" FROM "{tables[table_index]}" '
                f'WHERE "{column}" IS NOT NULL LIMIT 2'
            ).fetchall()
            values.append([row[0] for row in rows if not isinstance(row[0], bytes)])
        except sqlite3.Error:
            values.append([])
    connection.close()
    return values


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables", required=True)
    parser.add_argument("--database-dirs", nargs="+", required=True)
    args = parser.parse_args()

    output, missing = {}, []
    for db_id, record in load_schema_records(args.tables).items():
        paths = [os.path.join(d, db_id, f"{db_id}.sqlite") for d in args.database_dirs]
        database = next((p for p in paths if os.path.exists(p)), None)
        if database is None:
            missing.append(db_id)
            continue
        output[db_id] = sample_values(database, record)
    with open(values_path(args.tables), "w", encoding="utf-8") as f:
        json.dump(output, f)
    print(f"Wrote values for {len(output)} databases to {values_path(args.tables)}; "
          f"missing {len(missing)}: {missing[:10]}")


if __name__ == "__main__":
    main()
