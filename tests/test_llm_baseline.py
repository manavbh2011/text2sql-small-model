import unittest

from src.llm_baseline import clean_sql, request_cost


class LlmBaselineTests(unittest.TestCase):
    def test_clean_sql_strips_fences_and_newlines(self):
        self.assertEqual(clean_sql("```sql\nSELECT a\nFROM t;\n```"), "SELECT a FROM t")
        self.assertEqual(
            clean_sql("SELECT a\tFROM t  WHERE b < 3;"), "SELECT a FROM t WHERE b < 3"
        )

    def test_request_cost_uses_list_prices(self):
        usage = {"input_tokens": 1_000_000, "output_tokens": 1_000_000,
                 "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
        self.assertEqual(request_cost(usage, "claude-opus-5-5"), 24.0)


if __name__ == "__main__":
    unittest.main()
