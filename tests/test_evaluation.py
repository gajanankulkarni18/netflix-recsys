import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import math
import numpy as np

from recsys.evaluation import (
    precision_at_k, recall_at_k, ndcg_at_k, catalog_coverage, intra_list_diversity, evaluate_pipeline,
)


class TestMetrics(unittest.TestCase):
    def test_precision_at_k_hand_computed(self):
        recommended = [1, 2, 3, 4, 5]
        relevant = {2, 4, 99}
        # top-3: [1,2,3] -> 1 hit / 3 = 0.333...
        self.assertAlmostEqual(precision_at_k(recommended, relevant, k=3), 1 / 3, places=5)

    def test_recall_at_k_hand_computed(self):
        recommended = [1, 2, 3, 4, 5]
        relevant = {2, 4, 99}
        # top-5 catches {2,4} out of 3 relevant -> 2/3
        self.assertAlmostEqual(recall_at_k(recommended, relevant, k=5), 2 / 3, places=5)

    def test_ndcg_perfect_order_equals_1(self):
        recommended = [1, 2, 3]
        relevance = {1: 3.0, 2: 2.0, 3: 1.0}
        self.assertAlmostEqual(ndcg_at_k(recommended, relevance, k=3), 1.0, places=6)

    def test_ndcg_worst_order_less_than_1(self):
        recommended = [3, 2, 1]  # reversed from ideal
        relevance = {1: 3.0, 2: 2.0, 3: 1.0}
        score = ndcg_at_k(recommended, relevance, k=3)
        self.assertLess(score, 1.0)
        self.assertGreater(score, 0.0)

    def test_ndcg_empty_relevance_is_zero(self):
        self.assertEqual(ndcg_at_k([1, 2, 3], {}, k=3), 0.0)

    def test_catalog_coverage_full_vs_partial(self):
        recs = [[1, 2], [2, 3]]
        self.assertAlmostEqual(catalog_coverage(recs, catalog_size=4), 3 / 4)
        self.assertAlmostEqual(catalog_coverage(recs, catalog_size=3), 1.0)

    def test_intra_list_diversity_identical_items_is_zero(self):
        vectors = {1: np.array([1.0, 0.0]), 2: np.array([1.0, 0.0])}
        self.assertAlmostEqual(intra_list_diversity([1, 2], vectors), 0.0, places=5)

    def test_intra_list_diversity_orthogonal_items_is_one(self):
        vectors = {1: np.array([1.0, 0.0]), 2: np.array([0.0, 1.0])}
        self.assertAlmostEqual(intra_list_diversity([1, 2], vectors), 1.0, places=5)

    def test_evaluate_pipeline_skips_users_without_ground_truth(self):
        recs = {1: [10, 20], 2: [30, 40]}
        ground_truth = {1: {10}}  # user 2 has no held-out interactions
        relevance = {1: {10: 1.0, 20: 0.0}}
        report, summary = evaluate_pipeline(recs, ground_truth, relevance, catalog_size=100, k=2)
        self.assertEqual(summary["n_users_evaluated"], 1)


if __name__ == "__main__":
    unittest.main()
