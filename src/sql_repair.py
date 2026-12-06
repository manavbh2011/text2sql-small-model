"""Deterministic repairs for predicted SQL: wrong table aliases, near-miss column names,
and filter values that are absent from their column but match one stored value.

Each repair changes a query only when exactly one fix exists. Queries that cannot be
parsed, or that need no change, are returned unchanged as the original string.
"""
from __future__ import annotations

import difflib
import re
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope

DIALECT = "sqlite"
# Column names whose normalized forms are at least this similar count as a near miss.
COLUMN_SIMILARITY = 0.85


def normalize_name(name: str) -> str:
    return re.sub(r"[^0-9a-z]", "", name.lower())


def normalize_value(value: str) -> str:
    return re.sub(r"[^0-9a-z]", "", value.lower())


@dataclass
class Schema:
    """Table name -> column names, as stored in the database (original case)."""

    columns: dict[str, list[str]]
    lookup: dict[str, str] = field(init=False)

    def __post_init__(self) -> None:
        self.lookup = {table.lower(): table for table in self.columns}

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "Schema":
        tables = record["table_names_original"]
        columns: dict[str, list[str]] = {table: [] for table in tables}
        for table_index, column in record["column_names_original"]:
            if table_index >= 0:
                columns[tables[table_index]].append(column)
        return cls(columns)

    def table(self, name: str) -> str | None:
        return self.lookup.get(name.lower())

    def has_column(self, table: str, column: str) -> bool:
        return any(c.lower() == column.lower() for c in self.columns.get(table, []))

    def column(self, table: str, column: str) -> str | None:
        return next((c for c in self.columns.get(table, []) if c.lower() == column.lower()), None)


@dataclass
class RepairResult:
    sql: str
    repairs: list[str]
    rows: tuple | None = None  # set by repair_sql: rows of the returned query
    error: str | None = None   # set by repair_sql: its error message, if it fails


def _parse(sql: str) -> exp.Expression | None:
    try:
        tree = sqlglot.parse_one(sql, read=DIALECT)
    except (sqlglot.errors.ParseError, sqlglot.errors.TokenError, ValueError, RecursionError):
        return None  # RecursionError: degenerate, deeply nested model output
    return tree


def _scope_tables(scope, schema: Schema) -> dict[str, str]:
    """Alias (lower case) -> real table name for the base tables in one SELECT scope."""
    tables = {}
    for alias, source in scope.sources.items():
        if isinstance(source, exp.Table):
            real = schema.table(source.name)
            if real:
                tables[alias.lower()] = real
    return tables


def _identifier(name: str) -> exp.Identifier:
    quoted = not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name)
    return exp.to_identifier(name, quoted=quoted)


def repair_columns(sql: str, schema: Schema) -> RepairResult:
    """Fix column references that do not exist where the query puts them.

    - Wrong alias: ``T1.col`` where ``col`` is not in T1's table but is in exactly one
      other table of the same SELECT, so the qualifier is moved to that table's alias.
    - Near-miss name: a column that exists in no table of the SELECT, whose normalized
      name closely matches exactly one column of those tables, is renamed to it.
    """
    tree = _parse(sql)
    if tree is None:
        return RepairResult(sql, [])
    repairs = []
    for scope in traverse_scope(tree):
        tables = _scope_tables(scope, schema)
        if not tables:
            continue
        spelled = {alias.lower(): alias for alias in scope.sources}
        for column in scope.columns:
            name = column.name
            qualifier = column.table.lower()
            if qualifier:
                if qualifier not in tables:
                    continue  # derived table, outer reference, or unknown alias
                if schema.has_column(tables[qualifier], name):
                    continue
                owners = [alias for alias, table in tables.items() if schema.has_column(table, name)]
                if len(owners) == 1:
                    owner = spelled[owners[0]]
                    repairs.append(f"alias {column.table}.{name} -> {owner}.{name}")
                    column.set("table", exp.to_identifier(owner))
                    continue
                candidates = [(qualifier, c) for c in schema.columns[tables[qualifier]]]
            else:
                if any(schema.has_column(table, name) for table in tables.values()):
                    continue
                if len(scope.sources) != len(tables):
                    continue  # the name may come from a derived table or CTE
                if _is_select_alias(column, name):
                    continue
                candidates = [(alias, c) for alias, table in tables.items()
                              for c in schema.columns[table]]
            match = _near_miss(name, candidates)
            if match:
                alias, real = match
                column.set("this", _identifier(real))
                if qualifier:
                    column.set("table", exp.to_identifier(spelled[alias]))
                repairs.append(f"name {name} -> {real}")
    if not repairs:
        return RepairResult(sql, [])
    return RepairResult(tree.sql(dialect=DIALECT), repairs)


def _is_select_alias(column: exp.Column, name: str) -> bool:
    select = column.find_ancestor(exp.Select)
    return bool(select) and any(
        isinstance(e, exp.Alias) and e.alias.lower() == name.lower() for e in select.expressions
    )


def _near_miss(name: str, candidates: list[tuple[str, str]]) -> tuple[str, str] | None:
    target = normalize_name(name)
    if not target:
        return None
    scored = [
        (difflib.SequenceMatcher(None, target, normalize_name(column)).ratio(), alias, column)
        for alias, column in candidates
    ]
    best = [s for s in scored if s[0] >= COLUMN_SIMILARITY]
    distinct = {column.lower() for _, _, column in best}
    if len(distinct) != 1:
        return None
    top = max(best)
    return top[1], top[2]


def _resolve_column(column: exp.Column, tables: dict[str, str], schema: Schema) -> tuple[str, str] | None:
    """Return (table, column) for a column reference in a scope, if unambiguous."""
    qualifier = column.table.lower()
    if qualifier:
        table = tables.get(qualifier)
        real = schema.column(table, column.name) if table else None
        return (table, real) if real else None
    owners = [t for t in set(tables.values()) if schema.has_column(t, column.name)]
    if len(owners) != 1:
        return None
    return owners[0], schema.column(owners[0], column.name)


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _connect(database: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(f"{database.resolve().as_uri()}?mode=ro", uri=True)
    connection.text_factory = lambda raw: raw.decode("utf-8", errors="replace")
    connection.create_function("norm", 1, lambda v: normalize_value(v) if isinstance(v, str) else None,
                               deterministic=True)
    return connection


# (database, table, column, literal) -> replacement value, or None to keep the literal.
_SNAP_CACHE: dict[tuple[str, str, str, str], str | None] = {}


def _lookup_value(connection: sqlite3.Connection, table: str, column: str, value: str,
                  timeout_seconds: float) -> str | None:
    if not normalize_value(value):
        return None
    started = time.monotonic()
    connection.set_progress_handler(lambda: int(time.monotonic() - started > timeout_seconds), 10_000)
    source = f"FROM {_quote(table)}"
    try:
        if connection.execute(f"SELECT 1 {source} WHERE {_quote(column)} = ? LIMIT 1",
                              (value,)).fetchone():
            return None
        matches = connection.execute(
            f"SELECT DISTINCT {_quote(column)} {source} WHERE norm({_quote(column)}) = ? LIMIT 2",
            (normalize_value(value),)).fetchall()
    except sqlite3.Error:
        return None  # timeout or unusual column
    if len(matches) == 1 and isinstance(matches[0][0], str) and matches[0][0] != value:
        return matches[0][0]
    return None


def snap_values(sql: str, schema: Schema, database: Path, timeout_seconds: float = 10.0) -> RepairResult:
    """Replace string literals compared with ``=`` or ``IN`` that never occur in their column.

    The literal is replaced only when exactly one stored value of that column matches it
    after lower-casing and removing spaces and punctuation.
    """
    tree = _parse(sql)
    if tree is None:
        return RepairResult(sql, [])
    targets = []
    for scope in traverse_scope(tree):
        tables = _scope_tables(scope, schema)
        for node in scope.expression.find_all(exp.EQ, exp.In):
            if node.find_ancestor(exp.Select) is not scope.expression:
                continue
            column = node.this if isinstance(node.this, exp.Column) else None
            literals = []
            if isinstance(node, exp.EQ):
                if column is None and isinstance(node.expression, exp.Column):
                    column, literals = node.expression, [node.this]
                else:
                    literals = [node.expression]
            else:
                literals = list(node.expressions)
            literals = [l for l in literals if isinstance(l, exp.Literal) and l.is_string]
            if column is None or not literals:
                continue
            resolved = _resolve_column(column, tables, schema)
            if resolved:
                targets.extend((resolved, literal) for literal in literals)
    if not targets:
        return RepairResult(sql, [])

    repairs = []
    connection = None
    try:
        for (table, column), literal in targets:
            value = literal.this
            key = (str(database), table, column, value)
            if key not in _SNAP_CACHE:
                if connection is None:
                    connection = _connect(database)
                _SNAP_CACHE[key] = _lookup_value(connection, table, column, value, timeout_seconds)
            replacement = _SNAP_CACHE[key]
            if replacement is not None:
                literal.set("this", replacement)
                repairs.append(f"value {value!r} -> {replacement!r} in {table}.{column}")
    finally:
        if connection is not None:
            connection.close()
    if not repairs:
        return RepairResult(sql, [])
    return RepairResult(tree.sql(dialect=DIALECT), repairs)


def _execute(sql: str, database: Path, timeout_seconds: float):
    """Return (rows, None) if the query executes, else (None, error message)."""
    from src.execution import run_read_only_query

    try:
        return run_read_only_query(database, sql, timeout_seconds), None
    except (sqlite3.Error, ValueError) as exc:
        return None, str(exc)


def repair_sql(sql: str, schema: Schema, database: Path, timeout_seconds: float = 30.0,
               columns: bool = True, values: bool = True) -> RepairResult:
    """Apply column repairs to a query that fails with 'no such column', then value snapping.

    A repaired query is kept only if it executes. The result carries the rows (or error)
    of the returned query, so callers need not execute it again.
    """
    repairs: list[str] = []
    rows, error = _execute(sql, database, timeout_seconds)
    try:
        return _repair(sql, schema, database, timeout_seconds, columns, values, rows, error)
    except RecursionError:
        return RepairResult(sql, [], rows, error)  # too deeply nested to analyse; keep as is


def _repair(sql, schema, database, timeout_seconds, columns, values, rows, error) -> RepairResult:
    repairs: list[str] = []
    if columns and error and "no such column" in error:
        fixed = repair_columns(sql, schema)
        if fixed.repairs:
            fixed_rows, fixed_error = _execute(fixed.sql, database, timeout_seconds)
            if fixed_error is None:
                sql, rows, error, repairs = fixed.sql, fixed_rows, None, repairs + fixed.repairs
    if values:
        snapped = snap_values(sql, schema, database)
        if snapped.repairs:
            snapped_rows, snapped_error = _execute(snapped.sql, database, timeout_seconds)
            if snapped_error is None:
                sql, rows, error, repairs = snapped.sql, snapped_rows, None, repairs + snapped.repairs
    return RepairResult(sql, repairs, rows, error)
