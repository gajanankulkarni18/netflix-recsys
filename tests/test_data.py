import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recsys.data import generate_dataset, time_based_split


class TestDataGeneration(unittest.TestCase):
    def test_reproducibility(self):
        """Same seed -> identical dataset. Critical for reproducible experiments."""
        d1 = generate_dataset(n_users=100, n_items=50, n_interactions=800, seed=1)
        d2 = generate_dataset(n_users=100, n_items=50, n_interactions=800, seed=1)
        self.assertTrue(d1.interactions.equals(d2.interactions))

    def test_shapes_and_ids_in_range(self):
        d = generate_dataset(n_users=100, n_items=50, n_interactions=800, seed=1)
        self.assertEqual(len(d.users), 100)
        self.assertEqual(len(d.items), 50)
        self.assertTrue(d.interactions["user_id"].between(0, 99).all())
        self.assertTrue(d.interactions["item_id"].between(0, 49).all())

    def test_cold_start_users_exist(self):
        d = generate_dataset(n_users=200, n_items=80, n_interactions=2000,
                              cold_start_user_frac=0.1, seed=2)
        counts = d.interactions.groupby("user_id").size()
        cold_ids = range(0, 20)  # first 10% are constructed as cold
        cold_counts = [counts.get(u, 0) for u in cold_ids]
        self.assertTrue(max(cold_counts) <= 2, "cold-start users should have <=2 interactions")

    def test_time_based_split_no_leakage(self):
        d = generate_dataset(n_users=200, n_items=80, n_interactions=3000, seed=3)
        train, test, cutoff = time_based_split(d.interactions, test_frac=0.2)
        self.assertTrue((train["event_day"] <= cutoff).all())
        self.assertTrue((test["event_day"] > cutoff).all())
        self.assertEqual(len(train) + len(test), len(d.interactions))

    def test_watch_pct_bounds(self):
        d = generate_dataset(n_users=100, n_items=50, n_interactions=800, seed=4)
        self.assertTrue(d.interactions["watch_pct"].between(0, 1).all())

    def test_rating_bounds_when_present(self):
        d = generate_dataset(n_users=100, n_items=50, n_interactions=800, seed=5)
        rated = d.interactions.dropna(subset=["rating"])
        self.assertTrue(rated["rating"].between(1, 5).all())


if __name__ == "__main__":
    unittest.main()
