import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.execution import find_database, results_match, run_read_only_query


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
                "SELECT value FROM items",
            )
        )
        self.assertFalse(
            results_match(
                ((2,), (1,), (1,)),
                ((1,), (1,), (1,)),
                "SELECT value FROM items",
                "SELECT value FROM items",
            )
        )

    def test_ordered_results_preserve_order(self):
        self.assertFalse(
            results_match(
                ((2,), (1,)),
                ((1,), (2,)),
                "SELECT value FROM items ORDER BY value DESC",
                "SELECT value FROM items ORDER BY value",
            )
        )


if __name__ == "__main__":
    unittest.main()
