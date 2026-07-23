import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from recsys.data import generate_dataset, time_based_split
from recsys.candidate_generation import (
    ALSMatrixFactorization, ContentBasedRetriever, PopularityRetriever,
    MultiSourceCandidateGenerator,
)
from recsys.ranking import build_training_table, LearningToRankModel
from recsys.pipeline import RecommendationPipeline


def _build_pipeline(seed=99):
    d = generate_dataset(n_users=200, n_items=80, n_interactions=2500, seed=seed)
    train, test, cutoff = time_based_split(d.interactions)

    als = ALSMatrixFactorization(n_factors=8, n_iter=5).fit(train, n_users=len(d.users), n_items=len(d.items))
    cb = ContentBasedRetriever().fit(d.items, train)
    pop = PopularityRetriever().fit(train, d.items)
    gen = MultiSourceCandidateGenerator([als, cb, pop], k_per_source=25)

    hist_len = train.groupby("user_id").size().to_dict()
    table = build_training_table(train, gen, d.items, hist_len, negatives_per_positive=3)
    ranker = LearningToRankModel(n_estimators=40).fit(table, table["label"])

    item_vectors = {
        row.item_id: cb.item_vectors[cb.item_id_to_row[row.item_id]].toarray().ravel()
        for row in d.items.itertuples()
    }
    user_history = train.groupby("user_id")["item_id"].apply(list).to_dict()
    popularity_fallback = [iid for iid, _ in pop.recommend(-1, k=len(d.items))]

    pipeline = RecommendationPipeline(
        candidate_generator=gen, ranker=ranker, items=d.items, item_vectors=item_vectors,
        user_history=user_history, popularity_fallback=popularity_fallback,
    )
    return pipeline, d, train, test


class TestPipelineIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline, cls.d, cls.train, cls.test = _build_pipeline()

    def test_warm_user_gets_personalized_recs(self):
        warm_user = self.train["user_id"].value_counts().idxmax()
        result = self.pipeline.recommend(warm_user, k=10, current_day=int(self.train.event_day.max()))
        self.assertEqual(result.source, "personalized")
        self.assertLessEqual(len(result.item_ids), 10)
        self.assertEqual(len(result.item_ids), len(set(result.item_ids)), "no duplicate recommendations")

    def test_never_recommends_already_watched(self):
        warm_user = self.train["user_id"].value_counts().idxmax()
        watched = set(self.train[self.train.user_id == warm_user]["item_id"])
        result = self.pipeline.recommend(warm_user, k=10, current_day=int(self.train.event_day.max()))
        self.assertTrue(set(result.item_ids).isdisjoint(watched))

    def test_cold_start_user_falls_back_gracefully(self):
        """A user_id never seen anywhere in training must still get a
        non-empty, non-crashing response -- this is the #1 production
        edge case for any recommender.

        Note this exercises *graceful degradation*, not the hard
        no-candidates branch: the popularity retriever contributes
        candidates for any user_id regardless of history, so ALS and
        content-based simply abstain (empty contribution) while
        popularity carries the request through ranking. This is
        arguably the more realistic outcome than an all-or-nothing
        fallback flag -- see test_hard_fallback_when_every_source_is_empty
        below for the genuinely-empty-candidate-pool case.
        """
        never_seen = max(self.train["user_id"].max(), self.d.users["user_id"].max()) + 12345
        result = self.pipeline.recommend(never_seen, k=10, current_day=100)
        self.assertGreater(len(result.item_ids), 0)
        self.assertIn(result.source, {"personalized", "cold_start_fallback"})

    def test_hard_fallback_when_every_source_is_empty(self):
        """When candidate generation itself yields nothing (e.g. a
        catalog-wide outage in one region, or a brand-new tenant with an
        empty catalog), the pipeline must still return the global
        popularity fallback rather than an empty/crashing response."""
        from recsys.candidate_generation import MultiSourceCandidateGenerator

        class _EmptyRetriever:
            name = "empty"

            def recommend(self, user_id, k=50, include_seen=False):
                return []

        empty_gen = MultiSourceCandidateGenerator([_EmptyRetriever()])
        broken_pipeline = RecommendationPipeline(
            candidate_generator=empty_gen, ranker=self.pipeline.ranker, items=self.d.items,
            item_vectors=self.pipeline.item_vectors, user_history=self.pipeline.user_history,
            popularity_fallback=self.pipeline.popularity_fallback,
        )
        result = broken_pipeline.recommend(0, k=10)
        self.assertEqual(result.source, "cold_start_fallback")
        self.assertGreater(len(result.item_ids), 0)

    def test_latency_is_recorded_and_nonnegative(self):
        warm_user = self.train["user_id"].value_counts().idxmax()
        result = self.pipeline.recommend(warm_user, k=10)
        self.assertGreaterEqual(result.latency_ms, 0.0)

    def test_k_larger_than_catalog_does_not_crash(self):
        warm_user = self.train["user_id"].value_counts().idxmax()
        result = self.pipeline.recommend(warm_user, k=10_000)
        self.assertLessEqual(len(result.item_ids), len(self.d.items))

    def test_scores_align_with_item_ids_length(self):
        warm_user = self.train["user_id"].value_counts().idxmax()
        result = self.pipeline.recommend(warm_user, k=5)
        self.assertEqual(len(result.scores), len(result.item_ids))


if __name__ == "__main__":
    unittest.main()
