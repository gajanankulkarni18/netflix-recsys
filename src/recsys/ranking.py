"""
ranking.py
----------
Stage 2 of the pipeline: precisely score the few hundred candidates from
stage 1. This is where Netflix's public architecture talks put "hundreds
of features" and a much heavier model than retrieval can afford --
retrieval must be O(candidates) cheap across the whole catalog, ranking
only has to be cheap across a few hundred items per request, so we can
afford a non-linear model here.

We use GradientBoostingRegressor (sklearn) as a stand-in for
LightGBM/XGBoost (unavailable offline, but API-compatible: `fit(X, y)`,
`predict(X)`). Swapping in LightGBM in production is a one-line change --
the point of this module is the *feature engineering and evaluation
methodology*, not the specific GBM implementation.

Target label: watch_pct (regression) as a proxy for "did the user like
this enough to actually watch it" -- this is a conscious, named
simplification. In a real system you'd model multiple objectives
(watch, complete, rate-highly, add-to-list) and combine them, which is
worth raising explicitly in an interview as a "what I'd do with more
time" callout.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "collaborative_filtering", "content_based", "popularity",
    "n_sources", "days_since_release", "user_history_len",
]


def build_features(
    candidates: pd.DataFrame,
    user_id: int,
    items: pd.DataFrame,
    current_day: int,
    user_history_len: Dict[int, int],
) -> pd.DataFrame:
    """Join retrieval scores with item/user context into a flat feature table.

    Every retriever's score becomes a feature (not just a filter) -- this
    is the key idea that separates "retrieval" from "ranking": we don't
    throw away *which* retriever surfaced a candidate, we let the ranker
    learn how much to trust each source per situation (e.g. trust CF more
    for warm users, content-based more for new users).
    """
    df = candidates.copy()
    for col in ["collaborative_filtering", "content_based", "popularity"]:
        if col not in df.columns:
            df[col] = 0.0
    df["n_sources"] = (df[["collaborative_filtering", "content_based", "popularity"]] > 0).sum(axis=1)

    release_lookup = items.set_index("item_id")["release_day"]
    df["days_since_release"] = df["item_id"].map(release_lookup).apply(lambda r: max(current_day - r, 0))
    df["user_history_len"] = user_history_len.get(user_id, 0)
    df["user_id"] = user_id
    return df


class LearningToRankModel:
    """Point-wise LTR: regress on watch_pct, rank by predicted score.

    Point-wise is the simplest of the three classic LTR formulations
    (point-wise / pair-wise / list-wise). Worth being able to explain the
    trade-off live: point-wise is easy to train and debug but doesn't
    directly optimize ranking order; pair-wise (e.g. RankNet) or
    list-wise (e.g. LambdaMART, which is what LightGBM's `rank_xendcg`
    objective approximates) optimize the thing we actually care about
    (NDCG) at the cost of more complex training.
    """

    def __init__(self, **gbm_kwargs):
        params = dict(n_estimators=150, max_depth=3, learning_rate=0.08, subsample=0.9, random_state=13)
        params.update(gbm_kwargs)
        self.model = GradientBoostingRegressor(**params)
        self.scaler = StandardScaler()
        self._fitted = False

    def fit(self, feature_df: pd.DataFrame, labels: pd.Series):
        X = self.scaler.fit_transform(feature_df[FEATURE_COLUMNS].to_numpy())
        self.model.fit(X, labels.to_numpy())
        self._fitted = True
        return self

    def predict(self, feature_df: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Call fit() before predict().")
        X = self.scaler.transform(feature_df[FEATURE_COLUMNS].to_numpy())
        return self.model.predict(X)

    def feature_importances(self) -> Dict[str, float]:
        if not self._fitted:
            raise RuntimeError("Call fit() before feature_importances().")
        return dict(zip(FEATURE_COLUMNS, self.model.feature_importances_.tolist()))


def build_training_table(
    train_interactions: pd.DataFrame,
    candidate_generator,
    items: pd.DataFrame,
    user_history_len: Dict[int, int],
    negatives_per_positive: int = 4,
    seed: int = 3,
) -> pd.DataFrame:
    """Construct a labeled (features, watch_pct) table for the ranker.

    Positives: real interactions (label = observed watch_pct).
    Negatives: items the user did NOT interact with, sampled from the
    same candidate pool the ranker will see at inference time -- this
    matters. If you train on random negatives but serve on
    retrieval-filtered candidates, you get train/serve skew, a very
    common real-world bug worth naming explicitly.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for user_id, group in train_interactions.groupby("user_id"):
        current_day = int(group["event_day"].max())
        # include_seen=True: without it, retrievers would filter out the
        # very items we need as positive labels (see BaseRetriever docstring)
        cands = candidate_generator.generate(user_id, include_seen=True)
        if cands.empty:
            continue
        feats = build_features(cands, user_id, items, current_day, user_history_len)

        pos_items = set(group["item_id"])
        pos_rows = feats[feats["item_id"].isin(pos_items)].copy()
        watch_map = group.set_index("item_id")["watch_pct"].to_dict()
        pos_rows["label"] = pos_rows["item_id"].map(watch_map)

        neg_pool = feats[~feats["item_id"].isin(pos_items)]
        n_neg = min(len(neg_pool), len(pos_rows) * negatives_per_positive)
        if n_neg > 0:
            neg_rows = neg_pool.sample(n=n_neg, random_state=int(rng.integers(0, 1_000_000))).copy()
            neg_rows["label"] = 0.0
        else:
            # no positives (or no negatives available) for this user this round --
            # contribute an empty, correctly-typed frame rather than NaN-filled rows
            neg_rows = neg_pool.iloc[0:0].copy()
            neg_rows["label"] = neg_rows.get("label", pd.Series(dtype=float))

        rows.append(pd.concat([pos_rows, neg_rows], ignore_index=True))

    if not rows:
        return pd.DataFrame(columns=FEATURE_COLUMNS + ["item_id", "user_id", "label"])
    return pd.concat(rows, ignore_index=True)
