"""
rerank.py
---------
Stage 3: the ranker alone tends to produce a homogeneous top-N (five
near-identical action thrillers) because it's purely optimizing predicted
engagement per item, independent of the other items in the list. This
stage optimizes the *list as a whole*, which is what actually shows up on
a Netflix row.

Implements:
  - Maximal Marginal Relevance (MMR) for diversity vs. relevance trade-off
  - epsilon-greedy exploration slots (so the system can learn about items
    it's currently unsure about -- without this, popular items keep
    getting recommended, keep getting watched, keep looking popular:
    the classic recommender feedback loop / filter bubble problem)
  - hard business filters (already-watched, unavailable in region, etc.)
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd


def mmr_rerank(
    scored_items: pd.DataFrame,
    item_vectors: Dict[int, np.ndarray],
    k: int = 10,
    lambda_relevance: float = 0.7,
) -> List[int]:
    """Maximal Marginal Relevance re-ranking.

    score = lambda * relevance(i) - (1 - lambda) * max_sim(i, already_selected)

    lambda_relevance close to 1.0 -> almost pure relevance ranking.
    lambda_relevance close to 0.0 -> maximize diversity, ignore relevance.
    0.7 is a reasonable "mostly relevant, meaningfully diverse" default;
    in production this is usually A/B tested per surface (a "Because you
    watched X" row wants low diversity; a "Top Picks" row wants more).
    """
    candidates = scored_items.sort_values("rank_score", ascending=False).reset_index(drop=True)
    remaining = list(candidates["item_id"])
    relevance = dict(zip(candidates["item_id"], candidates["rank_score"]))

    # normalize relevance to [0, 1] so it's comparable to cosine similarity
    vals = np.array(list(relevance.values()))
    if vals.max() > vals.min():
        norm_relevance = {k_: (v - vals.min()) / (vals.max() - vals.min()) for k_, v in relevance.items()}
    else:
        norm_relevance = {k_: 0.5 for k_ in relevance}

    selected: List[int] = []
    while remaining and len(selected) < k:
        best_item, best_score = None, -np.inf
        for item in remaining:
            if item not in item_vectors:
                sim_penalty = 0.0
            elif not selected:
                sim_penalty = 0.0
            else:
                sims = [
                    _cosine(item_vectors[item], item_vectors[s])
                    for s in selected if s in item_vectors
                ]
                sim_penalty = max(sims) if sims else 0.0
            mmr_score = lambda_relevance * norm_relevance[item] - (1 - lambda_relevance) * sim_penalty
            if mmr_score > best_score:
                best_item, best_score = item, mmr_score
        selected.append(best_item)
        remaining.remove(best_item)
    return selected


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)


def apply_business_filters(
    scored_items: pd.DataFrame,
    already_seen: set,
    unavailable_items: set = frozenset(),
) -> pd.DataFrame:
    """Hard filters that must never be violated by ranking/exploration.

    These run *after* ranking (cheap set filter on a few hundred rows)
    rather than earlier, so the ranker's feature distributions stay
    representative of the true catalog -- filtering earlier can bias
    what the model learns "normal" candidates look like.
    """
    mask = ~scored_items["item_id"].isin(already_seen | unavailable_items)
    return scored_items[mask].reset_index(drop=True)


def inject_exploration(
    final_list: List[int],
    all_candidate_ids: Sequence[int],
    excluded: set,
    epsilon: float = 0.1,
    seed: int = 1,
) -> List[int]:
    """Epsilon-greedy: with probability epsilon, swap the lowest-ranked
    slot for a random unexplored candidate.

    Deliberately naive (real systems use Thompson sampling / bandits with
    uncertainty estimates) but demonstrates the *shape* of the fix for
    feedback-loop bias, which is the important interview point: pure
    argmax-on-predicted-score recommenders never learn they were wrong
    about an item they never showed.
    """
    if not final_list or epsilon <= 0:
        return final_list
    rng = np.random.default_rng(seed)
    if rng.random() >= epsilon:
        return final_list
    pool = [i for i in all_candidate_ids if i not in final_list and i not in excluded]
    if not pool:
        return final_list
    replacement = int(rng.choice(pool))
    out = final_list[:-1] + [replacement]
    return out
