"""
data.py
-------
Synthetic "Netflix-like" dataset generator.

Why synthetic instead of downloading MovieLens?
  This sandbox has no network access. In a real interview / take-home,
  swap `generate_dataset()` for a MovieLens-25M loader (see README) --
  the rest of the pipeline is agnostic to data source.

The generator deliberately injects the edge cases a staff-level design
review will probe you on:
  - Power-law popularity distribution (a few blockbusters, a long tail)
  - Cold-start users (0-1 interactions)
  - Cold-start items (never watched)
  - Implicit feedback (watched / watch %) vs explicit (rating)
  - Time ordering, so we can do a *time-based* train/test split
    (random splits leak future information -- a classic interview trap)
"""
from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta
from typing import List

import numpy as np
import pandas as pd

GENRES = [
    "action", "comedy", "drama", "romance", "sci-fi",
    "horror", "documentary", "animation", "thriller", "fantasy",
]


@dataclasses.dataclass(frozen=True)
class DatasetBundle:
    users: pd.DataFrame          # user_id, signup_day
    items: pd.DataFrame          # item_id, title, genres (list[str]), release_day, popularity_bias
    interactions: pd.DataFrame   # user_id, item_id, event_day, rating (1-5 or NaN), watch_pct, event_type


def _zipf_popularity(n_items: int, seed: int) -> np.ndarray:
    """Power-law item popularity weights (a handful of hits, long tail)."""
    rng = np.random.default_rng(seed)
    ranks = np.arange(1, n_items + 1)
    weights = 1.0 / np.power(ranks, 1.07)
    rng.shuffle(weights)
    return weights / weights.sum()


def generate_dataset(
    n_users: int = 2000,
    n_items: int = 500,
    n_interactions: int = 40000,
    n_days: int = 180,
    cold_start_user_frac: float = 0.08,
    cold_start_item_frac: float = 0.05,
    seed: int = 42,
) -> DatasetBundle:
    """Generate a reproducible synthetic implicit+explicit feedback dataset.

    Parameters mirror what you'd negotiate with an interviewer as "scale
    assumptions" -- n_users/n_items/n_interactions control sparsity, which
    directly determines whether matrix-factorization or content-based
    retrieval dominates.
    """
    rng = np.random.default_rng(seed)

    # --- users ---
    signup_days = rng.integers(0, n_days, size=n_users)
    users = pd.DataFrame({"user_id": np.arange(n_users), "signup_day": signup_days})

    # each user has a latent taste vector over genres (soft membership)
    user_taste = rng.dirichlet(alpha=np.ones(len(GENRES)) * 0.6, size=n_users)

    # --- items ---
    n_cold_items = int(n_items * cold_start_item_frac)
    release_days = rng.integers(0, n_days, size=n_items)
    # cold-start items released in the last 3 days (never had time to accumulate signal)
    release_days[-n_cold_items:] = rng.integers(n_days - 3, n_days, size=n_cold_items)

    items_rows = []
    popularity_bias = _zipf_popularity(n_items, seed)
    for i in range(n_items):
        n_g = rng.integers(1, 3)
        genres = list(np.array(GENRES)[rng.choice(len(GENRES), size=n_g, replace=False)])
        items_rows.append({
            "item_id": i,
            "title": f"Title_{i:04d}",
            "genres": genres,
            "release_day": int(release_days[i]),
            "popularity_bias": float(popularity_bias[i]),
        })
    items = pd.DataFrame(items_rows)

    # item embedding in genre space for affinity scoring
    item_genre_onehot = np.zeros((n_items, len(GENRES)))
    for i, g_list in enumerate(items["genres"]):
        for g in g_list:
            item_genre_onehot[i, GENRES.index(g)] = 1.0

    # --- interactions ---
    n_cold_users = int(n_users * cold_start_user_frac)
    warm_user_ids = np.arange(n_cold_users, n_users)  # cold users get far fewer events

    rows = []
    events_per_user = rng.poisson(lam=n_interactions / n_users, size=n_users)
    # suppress cold-start users to 0-2 interactions
    events_per_user[:n_cold_users] = rng.integers(0, 3, size=n_cold_users)

    for u in range(n_users):
        k = events_per_user[u]
        if k == 0:
            continue
        affinity = item_genre_onehot @ user_taste[u]           # taste match
        score = affinity + 0.3 * popularity_bias * n_items      # popularity prior
        score = np.clip(score, 1e-6, None)
        probs = score / score.sum()
        chosen = rng.choice(n_items, size=min(k, n_items), replace=False, p=probs)
        for it in chosen:
            day_low = max(users.loc[u, "signup_day"], items.loc[it, "release_day"])
            if day_low >= n_days:
                day_low = n_days - 1
            event_day = int(rng.integers(day_low, n_days))
            watch_pct = float(np.clip(rng.normal(0.6 + 0.3 * affinity[it], 0.2), 0.02, 1.0))
            rating = np.nan
            if rng.random() < 0.35:  # only ~35% of watches leave an explicit rating
                rating = float(np.clip(round(2 + 3 * affinity[it] + rng.normal(0, 0.7)), 1, 5))
            rows.append({
                "user_id": u,
                "item_id": int(it),
                "event_day": event_day,
                "watch_pct": watch_pct,
                "rating": rating,
                "event_type": "explicit" if not np.isnan(rating) else "implicit",
            })

    interactions = pd.DataFrame(rows).sort_values("event_day").reset_index(drop=True)
    return DatasetBundle(users=users, items=items, interactions=interactions)


def time_based_split(interactions: pd.DataFrame, test_frac: float = 0.2):
    """Split by event_day, not randomly.

    A random split lets the model "see the future" (a user's day-100
    interaction can leak into training even though it happened after a
    day-50 test interaction). Time-based split is what real feed/recsys
    teams use for offline eval because it matches production reality:
    you only ever have the past to predict the future.
    """
    cutoff_day = interactions["event_day"].quantile(1 - test_frac)
    train = interactions[interactions["event_day"] <= cutoff_day].copy()
    test = interactions[interactions["event_day"] > cutoff_day].copy()
    return train, test, cutoff_day
