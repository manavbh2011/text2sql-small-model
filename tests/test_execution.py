import sqlite3
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.download_spider_databases import extract_databases
from src.execution import (
    execution_outcome,
    find_database,
    results_match,
    run_read_only_query,
)


class ExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database = Path(self.temp_dir.name) / "sample.sqlite"
        with sqlite3.connect(self.database) as connection:
            connection.execute("CREATE TABLE items (value INTEGER)")
            connection.executemany("INSERT INTO items VALUES (?)", [(1,), (1,), (2,)])

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_runs_select_and_returns_rows(self):
        self.assertEqual(
            run_read_only_query(self.database, "SELECT value FROM items"),
            ((1,), (1,), (2,)),
        )

    def test_rejects_write_queries(self):
        with self.assertRaises(sqlite3.DatabaseError):
            run_read_only_query(self.database, "DELETE FROM items")

    def test_returns_text_as_bytes_for_legacy_invalid_utf8(self):
        with sqlite3.connect(self.database) as connection:
            connection.execute(
                "CREATE TABLE legacy_text (value TEXT)"
            )
            connection.execute(
                "INSERT INTO legacy_text VALUES (CAST(X'FF' AS TEXT))"
            )
        self.assertEqual(
            run_read_only_query(self.database, "SELECT value FROM legacy_text"),
            ((b"\xff",),),
        )

    def test_finds_standard_spider_layout(self):
        db_dir = Path(self.temp_dir.name) / "database" / "sample_db"
        db_dir.mkdir(parents=True)
        target = db_dir / "sample_db.sqlite"
        target.touch()
        self.assertEqual(find_database(str(db_dir.parent), "sample_db"), target)

    def test_unordered_results_compare_as_multisets(self):
        self.assertTrue(
            results_match(
                ((2,), (1,), (1,)),
                ((1,), (1,), (2,)),
                "SELECT value FROM items",
            )
        )
        self.assertFalse(
            results_match(
                ((2,), (1,), (1,)),
                ((1,), (1,), (1,)),
                "SELECT value FROM items",
            )
        )
        self.assertFalse(
            results_match(
                ((2,), (1,)),
                ((2,), (1,), (1,)),
                "SELECT value FROM items",
            )
        )

    def test_ordered_results_preserve_order(self):
        self.assertFalse(
            results_match(
                ((2,), (1,)),
                ((1,), (2,)),
                "SELECT value FROM items ORDER BY value",
            )
        )

    def test_prediction_order_is_ignored_without_reference_order_by(self):
        self.assertTrue(
            results_match(
                ((2,), (1,)),
                ((1,), (2,)),
                "SELECT value FROM items",
            )
        )

    def test_execution_outcome_partitions_errors_matches_and_mismatches(self):
        self.assertEqual(
            execution_outcome(None, ((1,),), "SELECT value"),
            "prediction_error",
        )
        self.assertEqual(
            execution_outcome(((1,),), None, "SELECT value"),
            "reference_error",
        )
        self.assertEqual(
            execution_outcome(((1,),), ((1,),), "SELECT value"),
            "match",
        )
        self.assertEqual(
            execution_outcome(((2,),), ((1,),), "SELECT value"),
            "mismatch",
        )

    def test_extracts_only_spider_sqlite_files(self):
        archive = Path(self.temp_dir.name) / "spider.zip"
        with zipfile.ZipFile(archive, "w") as zipped:
            zipped.writestr(
                "spider_data/database/sample_db/sample_db.sqlite",
                self.database.read_bytes(),
            )
            zipped.writestr("spider_data/tables.json", "[]")
        target = Path(self.temp_dir.name) / "installed"
        self.assertEqual(extract_databases(archive, target), 1)
        installed = target / "database" / "sample_db" / "sample_db.sqlite"
        self.assertTrue(installed.is_file())
        self.assertEqual(
            run_read_only_query(installed, "SELECT COUNT(*) FROM items"),
            ((3,),),
        )

    def test_set_execution_match_ignores_duplicates_and_order(self):
        from src.evaluate import score_predictions

        rows = [{"question": "q", "db_id": "db", "query": "SELECT value FROM items ORDER BY value"}] * 2
        metrics, examples = score_predictions(
            rows,
            ["SELECT DISTINCT value FROM items ORDER BY value DESC", "SELECT 3"],
            {"db": self.database},
        )
        self.assertEqual([e["set_execution_match"] for e in examples], [True, False])
        self.assertEqual(metrics["set_execution_accuracy"], 0.5)
        self.assertEqual(metrics["execution_accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()
