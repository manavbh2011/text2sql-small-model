import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from src.sample_vote import vote_one
from src.sql_repair import Schema, repair_columns, repair_sql, snap_values

RECORD = {
    "table_names_original": ["schools", "scores", "frpm"],
    "column_names_original": [
        [-1, "*"],
        [0, "CDSCode"], [0, "School"], [0, "Virtual"],
        [1, "cds"], [1, "AvgScrMath"],
        [2, "CDSCode"], [2, "Educational Option Type"],
    ],
}


class SqlRepairTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.database = Path(self.temp_dir.name) / "db.sqlite"
        with closing(sqlite3.connect(self.database)) as connection:
            connection.executescript("""
                CREATE TABLE schools (CDSCode TEXT, School TEXT, Virtual TEXT);
                CREATE TABLE scores (cds TEXT, AvgScrMath INTEGER);
                CREATE TABLE frpm (CDSCode TEXT, "Educational Option Type" TEXT);
                INSERT INTO schools VALUES ('1', 'Alpha High', 'F'), ('2', 'Beta High', 'N');
                INSERT INTO scores VALUES ('1', 450), ('2', 380);
                INSERT INTO frpm VALUES ('1', 'Continuation School'), ('2', 'Traditional');
            """)
            connection.commit()
        self.schema = Schema.from_record(RECORD)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_wrong_alias_moves_to_the_only_table_with_the_column(self):
        sql = ("SELECT COUNT(T1.CDSCode) FROM scores AS T1 INNER JOIN schools AS T2 "
               "ON T1.cds = T2.CDSCode WHERE T1.AvgScrMath > 400")
        result = repair_columns(sql, self.schema)
        self.assertEqual(result.repairs, ["alias T1.CDSCode -> T2.CDSCode"])
        self.assertIn("COUNT(T2.CDSCode)", result.sql)

    def test_ambiguous_alias_is_left_alone(self):
        sql = ("SELECT T1.CDSCode FROM scores AS T1 INNER JOIN schools AS T2 ON T1.cds = T2.CDSCode "
               "INNER JOIN frpm AS T3 ON T2.CDSCode = T3.CDSCode")
        self.assertEqual(repair_columns(sql, self.schema).repairs, [])

    def test_near_miss_column_name_is_renamed(self):
        result = repair_columns("SELECT Schol FROM schools", self.schema)
        self.assertEqual(result.repairs, ["name Schol -> School"])

    def test_valid_query_is_returned_unchanged(self):
        sql = "SELECT  School FROM schools WHERE Virtual = 'F'"
        result = repair_sql(sql, self.schema, self.database)
        self.assertEqual(result.sql, sql)
        self.assertEqual(result.rows, ((b"Alpha High",),))

    def test_value_is_snapped_to_the_single_matching_stored_value(self):
        sql = "SELECT CDSCode FROM frpm WHERE `Educational Option Type` = 'continuation school'"
        result = snap_values(sql, self.schema, self.database)
        self.assertEqual(len(result.repairs), 1)
        self.assertIn("'Continuation School'", result.sql)

    def test_existing_value_is_not_snapped(self):
        sql = "SELECT CDSCode FROM frpm WHERE `Educational Option Type` = 'Traditional'"
        self.assertEqual(snap_values(sql, self.schema, self.database).repairs, [])

    def test_repair_sql_returns_rows_of_repaired_query(self):
        sql = ("SELECT T1.School FROM scores AS T1 INNER JOIN schools AS T2 ON T1.cds = T2.CDSCode "
               "WHERE T1.AvgScrMath > 400")
        result = repair_sql(sql, self.schema, self.database)
        self.assertIsNone(result.error)
        self.assertEqual(result.rows, ((b"Alpha High",),))

    def test_vote_picks_majority_and_prefers_non_empty(self):
        gold = "SELECT School FROM schools WHERE Virtual = 'F'"
        candidates = [
            "SELECT School FROM schools WHERE Virtual = 'X'",   # empty result
            "SELECT School FROM schools WHERE Virtual = 'Y'",   # empty result
            "SELECT School FROM schools WHERE Virtual = 'Z'",   # empty result
            "SELECT School FROM schools WHERE Virtual = 'F'",   # correct, minority
            "SELECT nonsense FROM nowhere",                     # fails
        ]
        job = (candidates, RECORD, self.database, gold, 5.0, False, False)
        majority = vote_one(job)
        self.assertEqual(majority["pick_reason"], "majority")
        self.assertEqual(majority["votes"], 3)
        self.assertTrue(majority["oracle"])
        self.assertEqual(majority["num_failed"], 1)
        nonempty = vote_one(job[:-1] + (True,))
        self.assertEqual(nonempty["pick_reason"], "non-empty rule")
        self.assertEqual(nonempty["prediction"], candidates[3])


if __name__ == "__main__":
    unittest.main()
