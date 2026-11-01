import unittest

from src.compare_models import model_slug, parse_official_scores


class CompareModelsTests(unittest.TestCase):
    def test_model_slug_uses_checkpoint_directory_name(self):
        self.assertEqual(
            model_slug("outputs/t5-small-spider/checkpoint-1750"),
            "checkpoint-1750",
        )
        self.assertEqual(model_slug("google-t5/t5-base"), "t5-base")

    def test_parses_overall_official_scores(self):
        output = """=====================   EXECUTION ACCURACY     =====================
execution            0.585                0.244                0.213                0.072                0.293
====================== EXACT MATCHING ACCURACY =====================
exact match          0.613                0.258                0.213                0.090                0.309
"""
        self.assertEqual(parse_official_scores(output), (0.293, 0.309))

    def test_rejects_output_without_both_metrics(self):
        with self.assertRaises(ValueError):
            parse_official_scores("execution 0.1 0.2 0.3 0.4 0.5")


if __name__ == "__main__":
    unittest.main()
