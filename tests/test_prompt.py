import unittest

from src.data import final_sql
from src.data import format_input
from src.data import format_schema


class PromptTests(unittest.TestCase):
    def test_prompt_explicitly_requests_only_sql_and_includes_schema(self):
        prompt = format_input(
            "How many singers?",
            "concert_singer",
            {"concert_singer": "singer (id, name)"},
        )
        self.assertIn("Generate a SQL query for the English question", prompt)
        self.assertIn("Return only the SQL query.", prompt)
        self.assertIn("Question: How many singers?", prompt)
        self.assertIn("Database: concert_singer", prompt)
        self.assertIn("Schema: singer (id, name)", prompt)
        self.assertTrue(prompt.endswith("SQL:"))
        self.assertIn("Schema: singer (id, name)", prompt)

    def test_prompt_without_schema_still_has_explicit_sql_instruction(self):
        prompt = format_input("How many singers?", "concert_singer", {})
        self.assertIn("Return only the SQL query.", prompt)
        self.assertIn("Database: concert_singer", prompt)
        self.assertNotIn("Schema:", prompt)

    def test_evidence_follows_question_when_present(self):
        prompt = format_input("Q?", "db", {"db": "t (a)"}, evidence="a means age")
        self.assertIn("Question: Q?\nEvidence: a means age\nDatabase: db", prompt)

    def test_composite_primary_keys_are_marked(self):
        schema = {
            "table_names_original": ["pair"],
            "column_names_original": [[-1, "*"], [0, "a"], [0, "b"]],
            "primary_keys": [[1, 2]],
            "foreign_keys": [],
        }
        self.assertIn("pair (a [PK], b [PK])", format_schema(schema, "structured"))

    def test_structured_schema_marks_primary_keys_and_foreign_keys(self):
        schema = {
            "table_names_original": ["parent", "child"],
            "column_names_original": [
                [-1, "*"],
                [0, "id"],
                [1, "id"],
                [1, "parent_id"],
            ],
            "primary_keys": [1, 2],
            "foreign_keys": [[3, 1]],
        }
        formatted = format_schema(schema, "structured")
        self.assertIn("parent (id [PK])", formatted)
        self.assertIn("child (id [PK], parent_id)", formatted)
        self.assertIn("Foreign keys: child.parent_id -> parent.id", formatted)

    def test_names_that_need_quoting_are_backticked(self):
        record = {
            "table_names_original": ["Air Carriers", "lab"],
            "column_names_original": [
                [-1, "*"], [0, "Code"], [1, "T-BIL"], [1, "1st_value"], [1, "order"], [1, "type"],
            ],
        }
        self.assertEqual(
            format_schema(record),
            "`Air Carriers` (Code); lab (`T-BIL`, `1st_value`, `order`, type)",
        )

    def test_values_format_adds_types_and_example_values(self):
        record = {
            "table_names_original": ["patient"],
            "column_names_original": [[-1, "*"], [0, "id"], [0, "notes"], [0, "scan"]],
            "column_types": ["text", "integer", "text", "blob"],
            "primary_keys": [1],
        }
        values = [[], [1, 2], ["x" * 40, "ok"], []]
        self.assertEqual(
            format_schema(record, "values", values),
            f"patient (id [PK] integer (1, 2), notes text ('{'x' * 30}...', 'ok'), scan blob)",
        )

    def test_final_sql_takes_last_sql_block(self):
        answer = "1. Find the table.\n```sql\nSELECT 1\n```\nFinal:\n```sql\nSELECT 2\n```"
        self.assertEqual(final_sql(answer), "SELECT 2")
        self.assertEqual(final_sql("no block here"), "")


if __name__ == "__main__":
    unittest.main()
