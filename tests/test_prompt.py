import unittest

from src.data import format_input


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

    def test_prompt_without_schema_still_has_explicit_sql_instruction(self):
        prompt = format_input("How many singers?", "concert_singer", {})
        self.assertIn("Return only the SQL query.", prompt)
        self.assertIn("Database: concert_singer", prompt)
        self.assertNotIn("Schema:", prompt)


if __name__ == "__main__":
    unittest.main()
