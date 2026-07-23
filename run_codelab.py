"""
run_codelab.py
---------------
The single script that runs the ENTIRE pipeline end-to-end and prints an
evaluation report. Run this first to sanity-check your environment:

    python run_codelab.py

Then open notebooks/codelab.ipynb for the step-by-step, cell-by-cell
walkthrough with explanations (the "shareable playground").
"""
import logging
import sys
import time
from pathlib import Path

# Make `import recsys` work no matter what directory this script is run
# from (Windows cmd/PowerShell don't inherit PYTHONPATH the way a Unix
# shell might, so this avoids a `ModuleNotFoundError: No module named
# 'recsys'` on a fresh checkout).
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd

from recsys.data import generate_dataset, time_based_split, GENRES
from recsys.candidate_generation import (
    ALSMatrixFactorization, ContentBasedRetriever, PopularityRetriever,
    MultiSourceCandidateGenerator,
)
from recsys.ranking import build_training_table, LearningToRankModel
from recsys.rerank import mmr_rerank
from recsys.pipeline import RecommendationPipeline
from recsys.evaluation import evaluate_pipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def main():
    print("=" * 70)
    print("STEP 1/6: Generating synthetic Netflix-like dataset")
    print("=" * 70)
    d = generate_dataset(n_users=1500, n_items=400, n_interactions=25000, seed=42)
    train, test, cutoff_day = time_based_split(d.interactions, test_frac=0.2)
    print(f"users={len(d.users)} items={len(d.items)} interactions={len(d.interactions)}")
    print(f"train={len(train)} test={len(test)} time-split cutoff_day={cutoff_day}")

    print("\n" + "=" * 70)
    print("STEP 2/6: Fitting candidate generators (retrieval stage)")
    print("=" * 70)
    t0 = time.time()
    als = ALSMatrixFactorization(n_factors=24, n_iter=10).fit(
        train, n_users=len(d.users), n_items=len(d.items)
    )
    print(f"ALS fit in {time.time() - t0:.1f}s")
    cb = ContentBasedRetriever().fit(d.items, train)
    pop = PopularityRetriever().fit(train, d.items)
    gen = MultiSourceCandidateGenerator([als, cb, pop], k_per_source=40)

    print("\n" + "=" * 70)
    print("STEP 3/6: Building the ranker's training table + fitting LTR model")
    print("=" * 70)
    hist_len = train.groupby("user_id").size().to_dict()
    table = build_training_table(train, gen, d.items, hist_len, negatives_per_positive=4)
    print(f"training table: {table.shape[0]} rows "
          f"({(table['label'] > 0).sum()} positive, {(table['label'] == 0).sum()} negative)")
    ranker = LearningToRankModel(n_estimators=150).fit(table, table["label"])
    print("feature importances:", {k: round(v, 3) for k, v in ranker.feature_importances().items()})

    print("\n" + "=" * 70)
    print("STEP 4/6: Assembling the full pipeline (retrieval -> rank -> rerank)")
    print("=" * 70)
    item_vectors = {
        row.item_id: cb.item_vectors[cb.item_id_to_row[row.item_id]].toarray().ravel()
        for row in d.items.itertuples()
    }
    user_history = train.groupby("user_id")["item_id"].apply(list).to_dict()
    popularity_fallback = [iid for iid, _ in pop.recommend(-1, k=len(d.items))]

    pipeline = RecommendationPipeline(
        candidate_generator=gen, ranker=ranker, items=d.items, item_vectors=item_vectors,
        user_history=user_history, popularity_fallback=popularity_fallback,
        mmr_lambda=0.7, exploration_epsilon=0.1,
    )

    warm_user = train["user_id"].value_counts().idxmax()
    result = pipeline.recommend(warm_user, k=10, current_day=int(train.event_day.max()))
    print(f"sample recommendation for warm user {warm_user}: {result.item_ids}")
    print(f"latency: {result.latency_ms:.2f}ms  source={result.source}")

    print("\n" + "=" * 70)
    print("STEP 5/6: Offline evaluation on held-out (future) interactions")
    print("=" * 70)
    test_users = test["user_id"].unique()
    recommendations, ground_truth, relevance_scores = {}, {}, {}
    for u in test_users:
        res = pipeline.recommend(int(u), k=10, current_day=int(cutoff_day))
        recommendations[int(u)] = res.item_ids
        held_out = test[test.user_id == u]
        ground_truth[int(u)] = set(held_out["item_id"])
        relevance_scores[int(u)] = dict(zip(held_out["item_id"], held_out["watch_pct"]))

    report, summary = evaluate_pipeline(
        recommendations, ground_truth, relevance_scores, catalog_size=len(d.items),
        item_vectors=item_vectors, k=10,
    )
    print(f"Evaluated on {summary.get('n_users_evaluated', 0)} users with held-out future interactions")
    for metric, value in summary.items():
        if metric != "n_users_evaluated":
            print(f"  {metric:28s}: {value:.4f}")

    print("\n" + "=" * 70)
    print("STEP 6/6: Edge case smoke tests")
    print("=" * 70)
    never_seen_user = 10_000_000
    cold_result = pipeline.recommend(never_seen_user, k=10)
    print(f"never-before-seen user_id -> {len(cold_result.item_ids)} recs, source={cold_result.source}")

    huge_k_result = pipeline.recommend(warm_user, k=100_000)
    print(f"k > catalog size -> returned {len(huge_k_result.item_ids)} (catalog has {len(d.items)} items)")

    print("\nDone. See README.md for how each stage maps to a real Netflix-style architecture,")
    print("and notebooks/codelab.ipynb for an annotated, cell-by-cell walkthrough.")


if __name__ == "__main__":
    main()
