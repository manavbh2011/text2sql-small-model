import json
import tempfile
import unittest
from pathlib import Path

from src.format_spider_official_eval import read_examples, write_official_files


class OfficialEvaluationFormatTests(unittest.TestCase):
    def test_writes_aligned_spider_gold_and_prediction_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            results_path = root / "results.json"
            results_path.write_text(
                json.dumps(
                    {
                        "examples": [
                            {
                                "reference": "SELECT 1",
                                "prediction": "SELECT 2",
                                "db_id": "example",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            examples = read_examples(results_path)
            output_dir = root / "official"
            write_official_files(examples, output_dir)

            self.assertEqual(
                (output_dir / "gold.txt").read_text(encoding="utf-8"),
                "SELECT 1\texample\n",
            )
            self.assertEqual(
                (output_dir / "predictions.txt").read_text(encoding="utf-8"),
                "SELECT 2\n",
            )

    def test_rejects_sql_with_line_breaks(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            results_path = Path(temp_dir) / "results.json"
            results_path.write_text(
                json.dumps(
                    {
                        "examples": [
                            {
                                "reference": "SELECT 1",
                                "prediction": "SELECT\n2",
                                "db_id": "example",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                read_examples(results_path)


if __name__ == "__main__":
    unittest.main()
