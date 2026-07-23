import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from recsys.rerank import mmr_rerank, apply_business_filters, inject_exploration


class TestMMR(unittest.TestCase):
    def setUp(self):
        # 4 items: 0 and 1 are near-identical vectors (would look redundant
        # back to back); 2 and 3 are distinct.
        self.item_vectors = {
            0: np.array([1.0, 0.0, 0.0]),
            1: np.array([0.98, 0.02, 0.0]),
            2: np.array([0.0, 1.0, 0.0]),
            3: np.array([0.0, 0.0, 1.0]),
        }
        self.scored = pd.DataFrame({
            "item_id": [0, 1, 2, 3],
            "rank_score": [0.95, 0.90, 0.80, 0.75],
        })

    def test_pure_relevance_when_lambda_is_1(self):
        result = mmr_rerank(self.scored, self.item_vectors, k=4, lambda_relevance=1.0)
        self.assertEqual(result, [0, 1, 2, 3])  # pure score order

    def test_diversity_demotes_near_duplicate(self):
        """With diversity weighted in, item 1 (near-duplicate of the
        top pick) should NOT be picked second even though it has the
        second-highest raw relevance score."""
        result = mmr_rerank(self.scored, self.item_vectors, k=3, lambda_relevance=0.3)
        self.assertEqual(result[0], 0)
        self.assertNotEqual(result[1], 1, "near-duplicate should be demoted by diversity term")

    def test_mmr_returns_exactly_k_unique_items(self):
        result = mmr_rerank(self.scored, self.item_vectors, k=3, lambda_relevance=0.5)
        self.assertEqual(len(result), 3)
        self.assertEqual(len(set(result)), 3)


class TestBusinessFilters(unittest.TestCase):
    def test_already_seen_items_removed(self):
        df = pd.DataFrame({"item_id": [1, 2, 3, 4], "rank_score": [0.9, 0.8, 0.7, 0.6]})
        out = apply_business_filters(df, already_seen={2, 4})
        self.assertEqual(sorted(out["item_id"]), [1, 3])

    def test_unavailable_items_removed(self):
        df = pd.DataFrame({"item_id": [1, 2, 3], "rank_score": [0.9, 0.8, 0.7]})
        out = apply_business_filters(df, already_seen=set(), unavailable_items={3})
        self.assertEqual(sorted(out["item_id"]), [1, 2])


class TestExploration(unittest.TestCase):
    def test_exploration_never_reintroduces_excluded_items(self):
        final_list = [1, 2, 3]
        for trial_seed in range(20):
            out = inject_exploration(
                final_list, all_candidate_ids=[1, 2, 3, 4, 5, 6],
                excluded={4}, epsilon=1.0, seed=trial_seed,
            )
            self.assertNotIn(4, out)

    def test_epsilon_zero_never_changes_list(self):
        final_list = [1, 2, 3]
        out = inject_exploration(final_list, all_candidate_ids=[1, 2, 3, 4], excluded=set(), epsilon=0.0)
        self.assertEqual(out, final_list)


if __name__ == "__main__":
    unittest.main()
