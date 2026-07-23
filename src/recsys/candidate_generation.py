"""
candidate_generation.py
------------------------
Stage 1 of the pipeline: narrow ~500 (in production: tens of millions) of
items down to a few hundred candidates per user, cheaply.

This is the stage Netflix's tech blog describes as running several
retrieval algorithms *in parallel* and merging their outputs -- because
no single retriever is good at every situation:

  - CollaborativeFilteringRetriever: best when a user has watch history,
    captures "people like you also watched X" signal. Fails on cold-start.
  - ContentBasedRetriever: works even for a brand-new user/item because
    it only needs item metadata, not interaction history.
  - PopularityRetriever: the fallback of last resort -- always available,
    always defensible, rarely delightful. Also used to guarantee cold
    items get *some* exposure (exploration).

Design note: every retriever exposes the same interface
`recommend(user_id, k) -> list[(item_id, score)]` so the orchestrator can
treat them polymorphically and so you can add/remove retrievers without
touching downstream code (Strategy pattern).
"""
from __future__ import annotations

import abc
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class BaseRetriever(abc.ABC):
    name: str = "base"

    @abc.abstractmethod
    def recommend(self, user_id: int, k: int = 50, include_seen: bool = False) -> List[Tuple[int, float]]:
        """Return up to k (item_id, relevance_score) pairs, score in [0, 1].

        include_seen=True is used ONLY when building the ranker's training
        table. At serving time (include_seen=False, the default) a user's
        already-watched items are always excluded. Without this flag,
        every positive label would be systematically absent from the
        ranker's candidate pool (retrievers would filter out the very
        items we need as positive training examples) -- a real
        train/serve skew bug, not just a toy simplification. Note this
        does introduce mild leakage for the content-based retriever
        specifically (see its docstring); that trade-off is called out
        deliberately rather than hidden.
        """
        raise NotImplementedError


# --------------------------------------------------------------------------
# 1. Collaborative filtering via implicit-feedback ALS (Hu, Koren, Volinsky 2008)
# --------------------------------------------------------------------------
class ALSMatrixFactorization(BaseRetriever):
    """Alternating Least Squares for implicit feedback.

    Implemented from scratch (no `implicit` package available offline) --
    this is also exactly the kind of "derive it live" question a staff
    interview may ask: "how would ALS work if you couldn't use a library?"

    Model: confidence c_ui = 1 + alpha * r_ui  (r_ui = implicit strength,
    e.g. watch_pct). Preference p_ui = 1 if interacted else 0.
    Minimize  sum c_ui (p_ui - x_u . y_i)^2 + lambda (||X||^2 + ||Y||^2)

    Closed-form per-row updates (the whole point of ALS: each subproblem
    is ordinary weighted least squares, so it parallelizes trivially
    across users/items -- this is *why* production systems pick ALS
    over SGD-based MF at scale, and is a great interview talking point).
    """
    name = "collaborative_filtering"

    def __init__(self, n_factors: int = 32, reg: float = 0.05, alpha: float = 20.0,
                 n_iter: int = 15, seed: int = 7):
        self.n_factors = n_factors
        self.reg = reg
        self.alpha = alpha
        self.n_iter = n_iter
        self.seed = seed
        self._fitted = False

    def fit(self, interactions: pd.DataFrame, n_users: int, n_items: int):
        rng = np.random.default_rng(self.seed)
        strength = interactions["watch_pct"].fillna(0.5).clip(0.05, 1.0).to_numpy()
        rows = interactions["user_id"].to_numpy()
        cols = interactions["item_id"].to_numpy()

        # Confidence matrix as sparse (implicit "we only observe positives")
        C_minus_1 = sparse.csr_matrix(
            (self.alpha * strength, (rows, cols)), shape=(n_users, n_items)
        )
        P = sparse.csr_matrix((np.ones_like(strength), (rows, cols)), shape=(n_users, n_items))

        X = 0.1 * rng.standard_normal((n_users, self.n_factors))
        Y = 0.1 * rng.standard_normal((n_items, self.n_factors))
        reg_eye = self.reg * np.eye(self.n_factors)

        C_minus_1_T = C_minus_1.T.tocsr()
        P_T = P.T.tocsr()

        for _ in range(self.n_iter):
            YtY = Y.T @ Y
            for u in range(n_users):
                start, end = C_minus_1.indptr[u], C_minus_1.indptr[u + 1]
                item_idx = C_minus_1.indices[start:end]
                if len(item_idx) == 0:
                    continue
                Cu = C_minus_1.data[start:end] + 1.0
                Yu = Y[item_idx]
                Pu = P[u, item_idx].toarray().ravel()
                A = YtY + (Yu * (Cu - 1)[:, None]).T @ Yu + reg_eye
                b = (Yu * (Cu * Pu)[:, None]).sum(axis=0)
                X[u] = np.linalg.solve(A, b)

            XtX = X.T @ X
            for i in range(n_items):
                start, end = C_minus_1_T.indptr[i], C_minus_1_T.indptr[i + 1]
                user_idx = C_minus_1_T.indices[start:end]
                if len(user_idx) == 0:
                    continue
                Ci = C_minus_1_T.data[start:end] + 1.0
                Xi = X[user_idx]
                Pi = P_T[i, user_idx].toarray().ravel()
                A = XtX + (Xi * (Ci - 1)[:, None]).T @ Xi + reg_eye
                b = (Xi * (Ci * Pi)[:, None]).sum(axis=0)
                Y[i] = np.linalg.solve(A, b)

        self.X, self.Y = X, Y
        self._seen: Dict[int, set] = interactions.groupby("user_id")["item_id"].apply(set).to_dict()
        self.n_items = n_items
        self._fitted = True
        return self

    def recommend(self, user_id: int, k: int = 50, include_seen: bool = False) -> List[Tuple[int, float]]:
        if not self._fitted or user_id >= self.X.shape[0]:
            return []
        seen = self._seen.get(user_id, set())
        if not seen:
            return []  # cold-start user -> defer to other retrievers
        scores = self.Y @ self.X[user_id]
        scores = 1 / (1 + np.exp(-scores))  # squash to (0,1) for cross-retriever comparability
        order = np.argsort(-scores)
        out = []
        for item_id in order:
            if not include_seen and item_id in seen:
                continue
            out.append((int(item_id), float(scores[item_id])))
            if len(out) >= k:
                break
        return out


# --------------------------------------------------------------------------
# 2. Content-based retrieval (works for cold-start items and users with
#    at least one interaction; needs no collaborative signal at all)
# --------------------------------------------------------------------------
class ContentBasedRetriever(BaseRetriever):
    """TF-IDF over item genre tokens + cosine similarity.

    In production this embedding would come from a neural encoder over
    title/synopsis/cast/visual features (e.g. a two-tower model); TF-IDF
    is a transparent stand-in that keeps the pipeline runnable without
    GPU/network dependencies while preserving the same interface.

    Known simplification: when called with include_seen=True (training
    candidate generation only), a user with a single-item history will
    trivially score that same item at cosine similarity 1.0 against
    itself, since the "user vector" is the mean of their history vectors.
    This mildly inflates the content_based feature for exactly the
    positive labels we're trying to learn from -- acceptable for this
    educational pipeline, but the kind of leakage you'd hunt down with a
    train/test feature-distribution comparison in a real system.
    """
    name = "content_based"

    def fit(self, items: pd.DataFrame, interactions: pd.DataFrame):
        self.items = items.reset_index(drop=True)
        docs = items["genres"].apply(lambda gs: " ".join(gs))
        self.vectorizer = TfidfVectorizer()
        self.item_vectors = self.vectorizer.fit_transform(docs)
        self.item_id_to_row = {iid: r for r, iid in enumerate(items["item_id"])}
        self._history: Dict[int, list] = (
            interactions.sort_values("event_day")
            .groupby("user_id")["item_id"].apply(list).to_dict()
        )
        return self

    def recommend(self, user_id: int, k: int = 50, include_seen: bool = False) -> List[Tuple[int, float]]:
        history = self._history.get(user_id, [])
        if not history:
            return []
        recent = history[-5:]  # recency-weighted: last 5 watches define "current taste"
        rows = [self.item_id_to_row[i] for i in recent if i in self.item_id_to_row]
        if not rows:
            return []
        user_vec = self.item_vectors[rows].mean(axis=0)
        user_vec = np.asarray(user_vec)
        sims = cosine_similarity(user_vec, self.item_vectors).ravel()
        order = np.argsort(-sims)
        seen = set(history)
        out = []
        for row in order:
            item_id = int(self.items.iloc[row]["item_id"])
            if not include_seen and item_id in seen:
                continue
            out.append((item_id, float(sims[row])))
            if len(out) >= k:
                break
        return out


# --------------------------------------------------------------------------
# 3. Popularity retriever -- the cold-start / always-available fallback
# --------------------------------------------------------------------------
class PopularityRetriever(BaseRetriever):
    name = "popularity"

    def fit(self, interactions: pd.DataFrame, items: pd.DataFrame, half_life_days: float = 21.0):
        max_day = interactions["event_day"].max() if len(interactions) else 0
        decay = np.exp(-(max_day - interactions["event_day"]) * np.log(2) / half_life_days)
        weighted = interactions.assign(w=decay).groupby("item_id")["w"].sum()
        weighted = weighted.reindex(items["item_id"], fill_value=0.0)
        # Laplace smoothing so brand-new items aren't hard-zero (helps exploration)
        smoothed = (weighted + 0.5) / (weighted.sum() + 0.5 * len(items))
        self.scores = (smoothed / smoothed.max()).to_dict()
        self._seen: Dict[int, set] = interactions.groupby("user_id")["item_id"].apply(set).to_dict()
        return self

    def recommend(self, user_id: int, k: int = 50, include_seen: bool = False) -> List[Tuple[int, float]]:
        seen = set() if include_seen else self._seen.get(user_id, set())
        ranked = sorted(self.scores.items(), key=lambda kv: -kv[1])
        out = [(iid, score) for iid, score in ranked if iid not in seen][:k]
        return out


# --------------------------------------------------------------------------
# Orchestrator: fan-out to all retrievers, merge + dedup
# --------------------------------------------------------------------------
class MultiSourceCandidateGenerator:
    def __init__(self, retrievers: List[BaseRetriever], k_per_source: int = 50):
        self.retrievers = retrievers
        self.k_per_source = k_per_source

    def generate(self, user_id: int, include_seen: bool = False) -> pd.DataFrame:
        rows = []
        for retriever in self.retrievers:
            recs = retriever.recommend(user_id, k=self.k_per_source, include_seen=include_seen)
            for item_id, score in recs:
                rows.append({"item_id": item_id, "source": retriever.name, "source_score": score})
        if not rows:
            return pd.DataFrame(columns=["item_id", "source", "source_score"])
        df = pd.DataFrame(rows)
        # keep every source's score as a separate feature column for the ranker
        pivot = df.pivot_table(index="item_id", columns="source", values="source_score", aggfunc="max")
        pivot = pivot.reset_index()
        pivot.columns.name = None
        return pivot.fillna(0.0)
