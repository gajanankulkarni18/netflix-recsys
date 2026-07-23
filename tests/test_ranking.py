import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from recsys.data import generate_dataset, time_based_split
from recsys.candidate_generation import (
    ALSMatrixFactorization, ContentBasedRetriever, PopularityRetriever,
    MultiSourceCandidateGenerator,
)
from recsys.ranking import build_features, build_training_table, LearningToRankModel, FEATURE_COLUMNS


class TestRanking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = generate_dataset(n_users=150, n_items=60, n_interactions=1500, seed=21)
        cls.train, cls.test, cls.cutoff = time_based_split(cls.d.interactions)
        als = ALSMatrixFactorization(n_factors=8, n_iter=5).fit(
            cls.train, n_users=len(cls.d.users), n_items=len(cls.d.items)
        )
        cb = ContentBasedRetriever().fit(cls.d.items, cls.train)
        pop = PopularityRetriever().fit(cls.train, cls.d.items)
        cls.gen = MultiSourceCandidateGenerator([als, cb, pop], k_per_source=20)
        cls.hist_len = cls.train.groupby("user_id").size().to_dict()

    def test_build_features_has_all_required_columns(self):
        warm_user = self.train["user_id"].value_counts().idxmax()
        cands = self.gen.generate(warm_user)
        feats = build_features(cands, warm_user, self.d.items, current_day=100, user_history_len=self.hist_len)
        for col in FEATURE_COLUMNS:
            self.assertIn(col, feats.columns)
        self.assertTrue((feats["days_since_release"] >= 0).all())

    def test_training_table_has_positive_and_negative_labels(self):
        table = build_training_table(
            self.train.head(400), self.gen, self.d.items, self.hist_len, negatives_per_positive=3
        )
        self.assertFalse(table.empty)
        self.assertTrue((table["label"] > 0).any(), "should contain positive examples")
        self.assertTrue((table["label"] == 0).any(), "should contain sampled negative examples")

    def test_model_fits_and_predicts_in_valid_range(self):
        table = build_training_table(
            self.train.head(600), self.gen, self.d.items, self.hist_len, negatives_per_positive=3
        )
        model = LearningToRankModel(n_estimators=30)
        model.fit(table, table["label"])
        preds = model.predict(table)
        self.assertEqual(len(preds), len(table))
        self.assertFalse(np.isnan(preds).any())

    def test_predict_before_fit_raises(self):
        model = LearningToRankModel()
        dummy = pd.DataFrame({c: [0.0] for c in FEATURE_COLUMNS})
        with self.assertRaises(RuntimeError):
            model.predict(dummy)

    def test_feature_importances_sum_reasonable(self):
        table = build_training_table(
            self.train.head(600), self.gen, self.d.items, self.hist_len, negatives_per_positive=3
        )
        model = LearningToRankModel(n_estimators=30).fit(table, table["label"])
        importances = model.feature_importances()
        self.assertAlmostEqual(sum(importances.values()), 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
