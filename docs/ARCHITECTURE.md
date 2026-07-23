# Architecture: Netflix-Style Recommendation System (Staff-Level Design Doc)

This is the document to have open while narrating a whiteboard design in
an interview. It covers what the README doesn't: capacity assumptions,
scaling strategy, failure modes, and a structured edge-case checklist.

## 1. Requirements (the negotiation you'd have with an interviewer)

**Functional**
- Given a user, return a ranked list of N items they haven't seen, personalized to their taste.
- Must degrade gracefully for cold-start users and cold-start items.
- Must support "rows" with different intents (Continue Watching, Because You
  Watched X, Top Picks, Trending Now) — this repo builds the general-purpose
  case; each row in production is a different (retriever set, ranker,
  diversity-lambda) configuration of the same pipeline.

**Non-functional**
- Latency: end-user-facing recommendation calls typically budget **~100-200ms
  p99** for the whole request (this pipeline's retrieval+rank+rerank on a
  small catalog runs in ~20ms in this repo's demo — production catalogs are
  10-100x larger per stage, and the budget gets split roughly 40% retrieval /
  40% ranking / 20% everything else).
- Scale: millions of users, tens of thousands to low millions of items,
  requests per user on every home-page load (high read QPS, comparatively
  infrequent writes).
- Freshness: new interactions should influence recommendations within
  minutes-to-hours (near-real-time), not require a full retrain.

## 2. Data flow

```
Interaction events (watch, rate, browse) 
        │
        ▼
  Event pipeline (Kafka/Kinesis in production; a DataFrame here)
        │
        ├──────────────► Batch feature/model training (nightly-ish)
        │                    │
        │                    ▼
        │              Trained artifacts (ALS factors, ranker weights)
        │                    │
        ▼                    ▼
  Online feature store   Model registry
        │                    │
        └─────────┬──────────┘
                   ▼
         Recommendation service (this repo's pipeline.py)
                   │
                   ▼
              Client (UI)
```

This repo's `run_codelab.py` collapses "batch training" and "online serving"
into one script for a demo, but `pipeline.py` is deliberately structured so
the trained retrievers/ranker are just objects passed in — in production
those come from a model registry, loaded once at service startup, not
retrained per request.

## 3. Subsystem deep-dive

### 3.1 Candidate generation (`candidate_generation.py`)
- Runs **multiple retrievers in parallel** (a fan-out, not a pipeline) —
  latency is `max(retriever latencies)`, not their sum.
- Each retriever narrows the *entire* catalog down to O(hundreds) candidates.
  This is the stage where an ANN index (FAISS/ScaNN) would replace the exact
  brute-force scoring in `ALSMatrixFactorization.recommend` once the catalog
  no longer fits comfortably in a `Y @ x` dense matmul.
- **Why multiple sources, not one model**: collaborative filtering needs
  history, content-based needs metadata, popularity needs nothing — their
  failure modes don't overlap, so the union covers far more situations than
  any one of them alone.

### 3.2 Ranking (`ranking.py`)
- Takes the ~100-300 merged candidates and scores each with a heavier model.
- Feature set here is intentionally small (6 features) to stay
  interpretable for a codelab; production rankers commonly have
  **hundreds of features** (user embeddings, item embeddings, contextual
  features like device/time-of-day, cross features).
- **Point-wise vs. pair-wise vs. list-wise LTR** — this repo uses point-wise
  (regress on `watch_pct`) for simplicity. Be ready to discuss: pair-wise
  (RankNet-style, optimizes relative order of pairs) and list-wise
  (LambdaMART/`lambdarank`, directly optimizes NDCG) are strictly more
  aligned with the actual ranking objective, at the cost of more complex
  training loss functions.

### 3.3 Re-ranking (`rerank.py`)
- Business rules (hard filters) run here, not earlier, so the ranker's
  training/serving feature distributions stay representative of the true
  candidate pool (filtering upstream can bias what the model learns is
  "normal").
- MMR trades relevance for diversity at the *list* level.
- Exploration (epsilon-greedy here; bandits in production) is what breaks
  the feedback loop where "shown more -> watched more -> looks more
  popular -> shown even more."

### 3.4 Evaluation (`evaluation.py`)
- Offline metrics are a **gate, not proof** — see README. The single most
  important discipline here is the **time-based split** (`data.py`):
  evaluating on a random split silently leaks future behavior into training
  and inflates every number.

## 4. Scaling this beyond the demo's numbers

| Concern | This repo (demo scale) | Production approach |
|---|---|---|
| ALS training | Dense per-user/item loop in Python, O(minutes) for 1,500 users | `implicit` (C++/GPU), or Spark ALS, distributed across a cluster; retrained on a schedule (e.g. nightly), not per-request |
| Candidate retrieval | Exact `Y @ x` matmul over the whole item matrix | Approximate nearest-neighbor index (FAISS/ScaNN/HNSW) — sacrifices exactness for sub-linear lookup at millions of items |
| Ranking | In-process `GradientBoostingRegressor.predict` | Model server (e.g. Triton/TF-Serving) behind the recommendation service, or the ranker embedded and versioned alongside the service binary |
| Feature computation | Recomputed inline per request from in-memory DataFrames | Precomputed and materialized in a low-latency feature store (Redis/DynamoDB for online features; a batch warehouse for training-time features) — with train/serve consistency being the #1 operational risk of this layer |
| Serving | Single process (`RecommendationPipeline` object) | Horizontally scaled stateless service behind a load balancer; model artifacts loaded at startup, hot-reloaded on new model versions |
| Freshness | Static, computed once by `run_codelab.py` | Incremental/streaming updates to the online feature store; periodic (not per-request) retraining of ALS/ranker |

## 5. Failure modes and how this implementation handles them

| Failure | Symptom | Handling in this repo |
|---|---|---|
| Brand-new user, zero history | Every personalized retriever returns nothing | Popularity retriever still contributes candidates -> pipeline degrades to a popularity-heavy ranked list rather than crashing (`test_cold_start_user_falls_back_gracefully`) |
| Every retriever returns nothing (e.g. a broken retriever, an empty region-specific catalog) | Candidate DataFrame is entirely empty | Pipeline falls back to global `popularity_fallback` list explicitly (`test_hard_fallback_when_every_source_is_empty`) |
| `k` larger than the candidate pool | Caller expects `k` items, pipeline can only supply fewer | Returns as many as it validly can rather than padding with garbage or crashing (`test_k_larger_than_catalog_does_not_crash`) — **a real constraint worth naming out loud**: recommendation quality is bounded by what retrieval surfaced, not by k |
| A user re-requests recommendations mid-session after watching something | Should not immediately re-recommend what they just watched | `apply_business_filters` runs on every request against the live `already_seen` set |
| Train/serve skew (candidates seen at training time differ systematically from serving time) | Model looks good offline, underperforms online | Named explicitly via the `include_seen` flag (see README "bugs this test suite caught") — the general principle (train on the same distribution you'll serve on) generalizes far beyond this one bug |
| Popularity bias / feedback loops | System keeps recommending the same head items, catalog coverage collapses | `catalog_coverage` metric monitors for this; `inject_exploration` is the (simplified) mitigation |
| Duplicate items in a single response | Bad UX, wastes a slot | Explicitly tested (`test_multi_source_generator_merges_and_dedups`, `test_mmr_returns_exactly_k_unique_items`) |

## 6. What a staff-level interviewer will likely push on next

- "Your ranker only optimizes one label — how would you combine multiple
  objectives (completion, rating, retention)?" → weighted multi-task model,
  or a business-rules blending layer on top of several single-objective
  scores.
- "How do you handle a catalog with 10M+ items?" → ANN retrieval, sharding
  the item index, and reconsidering whether ALS-style factorization even
  scales (vs. a two-tower neural retrieval model trained to directly
  produce dot-product-friendly embeddings).
- "How would you A/B test a new ranker safely?" → shadow traffic first,
  then a small traffic percentage, guardrail metrics (session length,
  unsubscribe rate) in addition to the primary metric, and a fast rollback
  path.
- "What if the model itself becomes a liability (bias, filter bubbles)?"
  → this is exactly what `catalog_coverage`/`intra_list_diversity` and the
  exploration policy are for — be ready to discuss fairness/diversity as a
  first-class metric, not an afterthought.
