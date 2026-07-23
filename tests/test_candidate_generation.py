import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from recsys.data import generate_dataset, time_based_split
from recsys.candidate_generation import (
    ALSMatrixFactorization,
    ContentBasedRetriever,
    PopularityRetriever,
    MultiSourceCandidateGenerator,
)


class TestRetrievers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = generate_dataset(n_users=150, n_items=60, n_interactions=1500, seed=11)
        cls.train, cls.test, cls.cutoff = time_based_split(cls.d.interactions)

    def test_als_never_recommends_already_seen_items(self):
        als = ALSMatrixFactorization(n_factors=8, n_iter=5).fit(
            self.train, n_users=len(self.d.users), n_items=len(self.d.items)
        )
        warm_user = self.train["user_id"].value_counts().idxmax()
        seen = set(self.train[self.train.user_id == warm_user]["item_id"])
        recs = als.recommend(warm_user, k=20)
        rec_ids = {i for i, _ in recs}
        self.assertTrue(rec_ids.isdisjoint(seen))

    def test_als_returns_empty_for_cold_start_user(self):
        als = ALSMatrixFactorization(n_factors=8, n_iter=5).fit(
            self.train, n_users=len(self.d.users), n_items=len(self.d.items)
        )
        never_seen_user = set(range(len(self.d.users))) - set(self.train["user_id"])
        if never_seen_user:
            cold_user = next(iter(never_seen_user))
            self.assertEqual(als.recommend(cold_user, k=10), [])

    def test_als_scores_bounded_0_1(self):
        als = ALSMatrixFactorization(n_factors=8, n_iter=5).fit(
            self.train, n_users=len(self.d.users), n_items=len(self.d.items)
        )
        warm_user = self.train["user_id"].value_counts().idxmax()
        recs = als.recommend(warm_user, k=20)
        for _, score in recs:
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_content_based_cold_start_user_returns_empty(self):
        cb = ContentBasedRetriever().fit(self.d.items, self.train)
        never_seen_user = set(range(len(self.d.users))) - set(self.train["user_id"])
        if never_seen_user:
            cold_user = next(iter(never_seen_user))
            self.assertEqual(cb.recommend(cold_user, k=10), [])

    def test_popularity_retriever_always_returns_results(self):
        """Popularity is the fallback of last resort -- it must never be
        empty as long as the item catalog is non-empty, even for a user
        with zero history."""
        pop = PopularityRetriever().fit(self.train, self.d.items)
        brand_new_user_id = 999999  # not present anywhere
        recs = pop.recommend(brand_new_user_id, k=10)
        self.assertGreater(len(recs), 0)

    def test_multi_source_generator_merges_and_dedups(self):
        als = ALSMatrixFactorization(n_factors=8, n_iter=5).fit(
            self.train, n_users=len(self.d.users), n_items=len(self.d.items)
        )
        cb = ContentBasedRetriever().fit(self.d.items, self.train)
        pop = PopularityRetriever().fit(self.train, self.d.items)
        gen = MultiSourceCandidateGenerator([als, cb, pop], k_per_source=15)

        warm_user = self.train["user_id"].value_counts().idxmax()
        merged = gen.generate(warm_user)
        self.assertFalse(merged.empty)
        self.assertEqual(merged["item_id"].duplicated().sum(), 0, "no item should appear twice")
        for col in ["collaborative_filtering", "content_based", "popularity"]:
            self.assertIn(col, merged.columns)


if __name__ == "__main__":
    unittest.main()
