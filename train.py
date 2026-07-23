"""
train.py
--------
Builds every trained artifact (ALS factors, content-based vectorizer,
popularity table, the ranker) and serializes them to disk.

This is the file a CI/CD "training job" or scheduled batch pipeline would
run -- separately from, and much less often than, the serving process.
Run it once, get a `models/pipeline.pkl`; the serving app (`app.py`) then
just *loads* that file and never trains anything in the request path.

    python train.py                      # writes models/pipeline.pkl
    python train.py --n-users 5000 --n-items 800   # bigger demo dataset

Why pickle and not something fancier (ONNX, joblib, a model registry)?
Pickle is the simplest thing that actually works for this repo's mixed
bag of numpy arrays, a sklearn vectorizer, and a sklearn GBM -- and it's
the same mechanism `joblib` uses under the hood for sklearn objects. In a
real production system you'd register this artifact in a model registry
(MLflow, SageMaker Model Registry, a versioned S3/GCS path) instead of a
bare local file, specifically so the serving tier can pin to a known-good
version and roll back instantly if a new model regresses live metrics.
"""
from __future__ import annotations

import argparse
import logging
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from recsys.data import generate_dataset, time_based_split
from recsys.candidate_generation import (
    ALSMatrixFactorization, ContentBasedRetriever, PopularityRetriever,
    MultiSourceCandidateGenerator,
)
from recsys.ranking import build_training_table, LearningToRankModel
from recsys.pipeline import RecommendationPipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("recsys.train")


def build_pipeline(n_users: int, n_items: int, n_interactions: int, seed: int) -> RecommendationPipeline:
    logger.info("generating dataset: users=%s items=%s interactions=%s", n_users, n_items, n_interactions)
    d = generate_dataset(n_users=n_users, n_items=n_items, n_interactions=n_interactions, seed=seed)
    train, test, cutoff_day = time_based_split(d.interactions, test_frac=0.2)

    logger.info("fitting retrievers")
    als = ALSMatrixFactorization(n_factors=24, n_iter=10).fit(train, n_users=len(d.users), n_items=len(d.items))
    cb = ContentBasedRetriever().fit(d.items, train)
    pop = PopularityRetriever().fit(train, d.items)
    gen = MultiSourceCandidateGenerator([als, cb, pop], k_per_source=40)

    logger.info("building training table and fitting ranker")
    hist_len = train.groupby("user_id").size().to_dict()
    table = build_training_table(train, gen, d.items, hist_len, negatives_per_positive=4)
    ranker = LearningToRankModel(n_estimators=150).fit(table, table["label"])

    item_vectors = {
        row.item_id: cb.item_vectors[cb.item_id_to_row[row.item_id]].toarray().ravel()
        for row in d.items.itertuples()
    }
    user_history = train.groupby("user_id")["item_id"].apply(list).to_dict()
    popularity_fallback = [iid for iid, _ in pop.recommend(-1, k=len(d.items))]

    return RecommendationPipeline(
        candidate_generator=gen, ranker=ranker, items=d.items, item_vectors=item_vectors,
        user_history=user_history, popularity_fallback=popularity_fallback,
        mmr_lambda=0.7, exploration_epsilon=0.1,
    )


def main():
    parser = argparse.ArgumentParser(description="Train recsys pipeline artifacts for serving.")
    parser.add_argument("--n-users", type=int, default=1500)
    parser.add_argument("--n-items", type=int, default=400)
    parser.add_argument("--n-interactions", type=int, default=25000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="models/pipeline.pkl")
    args = parser.parse_args()

    t0 = time.time()
    pipeline = build_pipeline(args.n_users, args.n_items, args.n_interactions, args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(pipeline, f)

    logger.info("wrote %s (%.1fs total, %.1f KB)", out_path, time.time() - t0, out_path.stat().st_size / 1024)


if __name__ == "__main__":
    main()
