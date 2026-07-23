"""
pipeline.py
-----------
Orchestrates the full request path:

    request -> candidate generation (fan-out) -> feature build ->
    ranking -> business filters -> MMR diversity -> exploration -> response

This mirrors the shape of a real recommendation service's request
handler, and is the object you'd sketch on a whiteboard first, then
drill into subsystems as the interviewer probes.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .candidate_generation import MultiSourceCandidateGenerator
from .ranking import LearningToRankModel, build_features
from .rerank import apply_business_filters, inject_exploration, mmr_rerank

logger = logging.getLogger("recsys.pipeline")


@dataclass
class RecommendationResult:
    user_id: int
    item_ids: List[int]
    scores: List[float]
    source: str  # "personalized" | "cold_start_fallback"
    latency_ms: float
    debug: dict = field(default_factory=dict)


class RecommendationPipeline:
    def __init__(
        self,
        candidate_generator: MultiSourceCandidateGenerator,
        ranker: LearningToRankModel,
        items: pd.DataFrame,
        item_vectors: Dict[int, np.ndarray],
        user_history: Dict[int, list],
        popularity_fallback: List[int],
        mmr_lambda: float = 0.7,
        exploration_epsilon: float = 0.1,
    ):
        self.candidate_generator = candidate_generator
        self.ranker = ranker
        self.items = items
        self.item_vectors = item_vectors
        self.user_history = user_history
        self.popularity_fallback = popularity_fallback
        self.mmr_lambda = mmr_lambda
        self.exploration_epsilon = exploration_epsilon

    def recommend(self, user_id: int, k: int = 10, current_day: Optional[int] = None) -> RecommendationResult:
        t0 = time.perf_counter()
        history = set(self.user_history.get(user_id, []))
        current_day = current_day if current_day is not None else 0

        candidates = self.candidate_generator.generate(user_id)

        # --- Edge case: no candidates at all (brand-new user, empty catalog
        # slice) -- fall back to global popularity rather than an empty response.
        if candidates.empty:
            logger.info("user_id=%s cold_start_fallback reason=no_candidates", user_id)
            fallback = [i for i in self.popularity_fallback if i not in history][:k]
            return RecommendationResult(
                user_id=user_id, item_ids=fallback, scores=[0.0] * len(fallback),
                source="cold_start_fallback", latency_ms=(time.perf_counter() - t0) * 1000,
                debug={"reason": "no_candidates"},
            )

        user_hist_len = {user_id: len(history)}
        features = build_features(candidates, user_id, self.items, current_day, user_hist_len)
        features["rank_score"] = self.ranker.predict(features)

        filtered = apply_business_filters(features, already_seen=history)
        if filtered.empty:
            logger.info("user_id=%s cold_start_fallback reason=all_filtered", user_id)
            fallback = [i for i in self.popularity_fallback if i not in history][:k]
            return RecommendationResult(
                user_id=user_id, item_ids=fallback, scores=[0.0] * len(fallback),
                source="cold_start_fallback", latency_ms=(time.perf_counter() - t0) * 1000,
                debug={"reason": "all_filtered"},
            )

        # Diversify top-N via MMR rather than pure argmax
        pool_size = min(len(filtered), max(k * 3, k))  # only diversify within a reasonable pool
        top_pool = filtered.sort_values("rank_score", ascending=False).head(pool_size)
        ranked_ids = mmr_rerank(top_pool, self.item_vectors, k=k, lambda_relevance=self.mmr_lambda)

        ranked_ids = inject_exploration(
            ranked_ids, all_candidate_ids=list(filtered["item_id"]),
            excluded=history, epsilon=self.exploration_epsilon,
        )

        score_lookup = dict(zip(filtered["item_id"], filtered["rank_score"]))
        scores = [float(score_lookup.get(i, 0.0)) for i in ranked_ids]

        return RecommendationResult(
            user_id=user_id, item_ids=ranked_ids, scores=scores,
            source="personalized", latency_ms=(time.perf_counter() - t0) * 1000,
            debug={"n_candidates": len(candidates), "n_after_filter": len(filtered)},
        )
