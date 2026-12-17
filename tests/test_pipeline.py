import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline import bayesian_average, build_features, clean_ratings, read_csv  # noqa: E402


class RatingsTests(unittest.TestCase):
    def test_cleaning_dedupes_and_rejects_bad_rating(self):
        ratings, rejects = clean_ratings(read_csv(ROOT / "data/ratings.csv"))
        self.assertEqual(len(ratings), 17)
        self.assertEqual(len(rejects), 1)
        duplicate = [r for r in ratings if r["user_id"] == "U005" and r["item_id"] == "M001"][0]
        self.assertEqual(duplicate["rating"], 4.0)

    def test_bayesian_average_shrinks_small_samples(self):
        self.assertLess(bayesian_average([5.0], 3.5), 5.0)
        self.assertGreater(bayesian_average([5.0] * 20, 3.5), bayesian_average([5.0], 3.5))

    def test_feature_tables_and_cold_start(self):
        items = read_csv(ROOT / "data/items.csv")
        ratings, _ = clean_ratings(read_csv(ROOT / "data/ratings.csv"))
        features = build_features(items, ratings)
        self.assertEqual(len(features["item_features"]), 8)
        self.assertTrue(features["similar_items"])
        self.assertTrue(features["cold_start_items"])


if __name__ == "__main__":
    unittest.main()
