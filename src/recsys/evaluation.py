"""
evaluation.py
-------------
Offline evaluation metrics. A staff-level discussion of a recsys should
distinguish:

  1. Accuracy metrics (precision@k, recall@k, NDCG@k) -- "did we surface
     things the user actually engaged with?"
  2. Beyond-accuracy metrics (coverage, diversity, novelty) -- "are we
     stuck recommending the same 20 popular items to everyone?" A model
     can win on precision@k while quietly collapsing the catalog to a
     handful of items -- these metrics catch that.
  3. The offline/online gap -- offline metrics are computed against
     *historical* behavior, which was itself shaped by the *previous*
     recommender (a feedback loop again). A model can improve offline
     NDCG while making the live product worse. This is why every mature
     recsys team ships offline metrics as a *gate*, not a *proof*, and
     validates with online A/B tests before rollout.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd


def precision_at_k(recommended: Sequence[int], relevant: set, k: int) -> float:
    if k == 0:
        return 0.0
    top_k = recommended[:k]
    if not top_k:
        return 0.0
    hits = sum(1 for i in top_k if i in relevant)
    return hits / len(top_k)


def recall_at_k(recommended: Sequence[int], relevant: set, k: int) -> float:
    if not relevant:
        return 0.0
    top_k = recommended[:k]
    hits = sum(1 for i in top_k if i in relevant)
    return hits / len(relevant)


def ndcg_at_k(recommended: Sequence[int], relevance: Dict[int, float], k: int) -> float:
    """Normalized Discounted Cumulative Gain.

    Rewards getting the *most* relevant items *highest* in the list, not
    just present somewhere in the top-k (unlike precision/recall).
    """
    top_k = recommended[:k]
    dcg = sum(relevance.get(item, 0.0) / np.log2(pos + 2) for pos, item in enumerate(top_k))
    ideal_gains = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(gain / np.log2(pos + 2) for pos, gain in enumerate(ideal_gains))
    return float(dcg / idcg) if idcg > 0 else 0.0


def catalog_coverage(all_recommended: List[List[int]], catalog_size: int) -> float:
    """Fraction of the entire catalog that ever appears in any user's list.

    Low coverage = the system is only ever surfacing a narrow slice of
    the catalog (popularity bias / filter bubble at the system level).
    """
    unique_items = set()
    for rec_list in all_recommended:
        unique_items.update(rec_list)
    return len(unique_items) / catalog_size if catalog_size else 0.0


def intra_list_diversity(item_ids: Sequence[int], item_vectors: Dict[int, np.ndarray]) -> float:
    """Average pairwise (1 - cosine similarity) within one user's list.

    0 = every recommended item is identical in content-space,
    1 = maximally diverse. Complements precision/recall, which say
    nothing about whether the 10 recommended items are 10 flavors of
    the same movie.
    """
    vectors = [item_vectors[i] for i in item_ids if i in item_vectors]
    if len(vectors) < 2:
        return 0.0
    sims = []
    for a in range(len(vectors)):
        for b in range(a + 1, len(vectors)):
            denom = np.linalg.norm(vectors[a]) * np.linalg.norm(vectors[b])
            sim = float(np.dot(vectors[a], vectors[b]) / denom) if denom else 0.0
            sims.append(sim)
    return 1.0 - float(np.mean(sims))


def evaluate_pipeline(
    recommendations: Dict[int, List[int]],
    ground_truth: Dict[int, set],
    relevance_scores: Dict[int, Dict[int, float]],
    catalog_size: int,
    item_vectors: Dict[int, np.ndarray] = None,
    k: int = 10,
) -> pd.DataFrame:
    """Aggregate metric report across all evaluated users."""
    rows = []
    for user_id, rec_list in recommendations.items():
        relevant = ground_truth.get(user_id, set())
        if not relevant:
            continue  # can't score users with no held-out ground truth
        rel_scores = relevance_scores.get(user_id, {})
        row = {
            "user_id": user_id,
            "precision@k": precision_at_k(rec_list, relevant, k),
            "recall@k": recall_at_k(rec_list, relevant, k),
            "ndcg@k": ndcg_at_k(rec_list, rel_scores, k),
        }
        if item_vectors:
            row["intra_list_diversity"] = intra_list_diversity(rec_list[:k], item_vectors)
        rows.append(row)

    report = pd.DataFrame(rows)
    summary = report.drop(columns="user_id").mean().to_dict() if not report.empty else {}
    summary["catalog_coverage"] = catalog_coverage(list(recommendations.values()), catalog_size)
    summary["n_users_evaluated"] = len(report)
    return report, summary
