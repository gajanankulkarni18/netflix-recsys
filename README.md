# Netflix-Style Recommendation System — Staff Engineer Codelab

A working, tested, multi-stage recommendation pipeline built to practice the
system-design depth expected in a **Staff Software Engineer** interview at a
MAANG(-adjacent) company, using the recommendation domain as the running
example (the same domain Netflix, YouTube, and LinkedIn have all publicly
written about).

This is not a toy "cosine similarity in 10 lines" demo. It implements the
**three-stage architecture** real large-scale recommenders use — candidate
generation, ranking, and re-ranking — with the edge cases, evaluation
methodology, and design trade-offs a staff-level interview will probe.

```
┌─────────────┐     ┌──────────────────┐     ┌───────────────┐     ┌────────────┐
│   Request    │ --> │ Candidate         │ --> │   Ranking     │ --> │ Re-ranking │ --> Response
│ (user_id, k) │     │ Generation        │     │ (LTR model)   │     │ (MMR +     │
│              │     │ (ALS + content +  │     │               │     │ explore +  │
│              │     │  popularity, in   │     │               │     │ filters)   │
│              │     │  parallel)        │     │               │     │            │
└─────────────┘     └──────────────────┘     └───────────────┘     └────────────┘
     ~ms                ~10s-100s ms              ~10-50ms             ~1-5ms
   (per request)      (thousands -> hundreds)  (hundreds scored)   (final top-N)
```

## Quickstart

```bash
pip install -r requirements.txt          # numpy/pandas/scikit-learn/scipy required;
                                           # fastapi/uvicorn only needed for serving.py
python run_codelab.py                     # runs the whole pipeline end-to-end, prints a report
python -m pytest tests/ -v                # or: python -m unittest discover -s tests -v
jupyter notebook notebooks/codelab.ipynb  # the annotated, shareable playground

# Deploy as a real HTTP service (see docs/DEPLOYMENT.md for Docker + free-tier hosting):
python train.py                                    # writes models/pipeline.pkl
uvicorn app:app --host 0.0.0.0 --port 8000          # starts the API
python smoke_test_live.py --url http://localhost:8000  # tests it live, over HTTP
```

Everything in this repo runs on **numpy / pandas / scikit-learn / scipy
only** — no GPU, no network, no external services required. That's a
deliberate constraint (see "Library choices" below) so you can run and
modify every line yourself, and it doubles as an exercise in "what do you
do when you can't just `pip install` the production library."

## Project layout

```
netflix-recsys/
├── src/recsys/
│   ├── data.py                 # synthetic dataset generator + time-based split
│   ├── candidate_generation.py # ALS (from scratch), content-based, popularity retrievers
│   ├── ranking.py              # feature engineering + gradient-boosted LTR model
│   ├── rerank.py                # MMR diversity, business filters, exploration
│   ├── evaluation.py            # precision@k, recall@k, NDCG@k, coverage, diversity
│   ├── pipeline.py              # orchestrates all stages + cold-start fallback
│   └── serving.py               # FastAPI app factory
├── tests/                       # 40 unit + integration tests, all passing
├── notebooks/codelab.ipynb      # cell-by-cell annotated walkthrough
├── docs/ARCHITECTURE.md         # full staff-level system design writeup
├── docs/DEPLOYMENT.md           # deploy locally, in Docker, and to a free-tier host, then live-test it
├── train.py                     # batch job: builds + pickles the pipeline artifact
├── app.py                       # serving entrypoint: loads the artifact, exposes the API
├── smoke_test_live.py           # HTTP-level tests against a RUNNING server (not in-process)
├── Dockerfile
├── run_codelab.py               # single script, runs everything end-to-end
└── requirements.txt
```

## How this maps to a real Netflix-style architecture

This is a **reference implementation of a well-documented public pattern**,
not Netflix's actual code (which is proprietary). The mapping to publicly
discussed architecture:

| This repo | Real-world equivalent | Why it's built this way |
|---|---|---|
| `ALSMatrixFactorization` | Collaborative filtering retrieval (implicit feedback MF) | Cheap, captures "people like you" signal without needing item content |
| `ContentBasedRetriever` | Embedding-based content retrieval (two-tower models in production) | Only strategy that works for brand-new items with zero interaction history |
| `PopularityRetriever` | Trending / "Top 10" rows | Universal fallback; guarantees a non-empty response |
| `MultiSourceCandidateGenerator` | Multi-channel candidate generation, fanned out in parallel | No single retriever has good recall in every situation |
| `LearningToRankModel` | The ranking stage (LightGBM/DNN in production) | Affordable to run a heavier model on ~100 candidates vs. the whole catalog |
| `mmr_rerank` + `inject_exploration` | Row/page construction, diversity + exploration policies | A ranker alone optimizes each item independently, not the list as a whole |
| `time_based_split` + `evaluate_pipeline` | Offline evaluation harness | Must mirror production reality: only the past predicts the future |
| `serving.py` | The online serving tier | Where caching, feature stores, and SLAs actually live |

## Library choices and why

| Library | Used for | Parameters worth knowing |
|---|---|---|
| **numpy** | ALS matrix factorization from scratch | `n_factors` (latent dim, 16-64 typical), `alpha` (confidence scaling on implicit signal, 15-40 typical), `reg` (L2 regularization) |
| **pandas** | All tabular data movement, feature joins | — |
| **scipy.sparse** | Sparse confidence/preference matrices for ALS (avoids materializing a dense `n_users × n_items` matrix) | `csr_matrix` for row-slicing efficiency during the ALS user-factor update |
| **scikit-learn `TfidfVectorizer`** | Content-based item embeddings from genre tokens | Default params; swap for `sentence-transformers` in production for text/synopsis embeddings |
| **scikit-learn `cosine_similarity`** | Content-based retrieval scoring | — |
| **scikit-learn `GradientBoostingRegressor`** | Point-wise learning-to-rank | `n_estimators=150`, `max_depth=3` (shallow trees, avoid overfitting on a few hundred candidates), `learning_rate=0.08`, `subsample=0.9` (stochastic GBM, reduces variance) |
| **scikit-learn `StandardScaler`** | Feature normalization before GBM | GBMs don't strictly need scaling, but it's included so this ranker is a drop-in swap for a linear/DNN ranker later |
| **FastAPI + pydantic** (serving.py only) | Request/response schema validation, the actual HTTP service | `Field(ge=1, le=50)` bounds `k` server-side so a client can't request an unbounded response |

### Why implement ALS from scratch instead of using `implicit`?

Two reasons, both deliberate:
1. **This sandbox has no network access**, so `pip install implicit`
   (a C-extension package) isn't available — the same situation you might
   face in a locked-down interview environment or an air-gapped codelab.
2. **"Implement ALS from memory" is itself a common staff-level interview
   question.** Having built it once, you can explain *why* ALS parallelizes
   well (each user/item factor update is an independent weighted least
   squares problem — see `candidate_generation.py` docstring) instead of
   reciting it from a blog post.

In a real production system, swap in `implicit.als.AlternatingLeastSquares`
(GPU/multi-threaded C++ under the hood) — same math, much faster. The
interface (`fit`, `recommend`) is designed to make that swap a two-line
change.

## Testing strategy

40 tests across 6 files, run with either `pytest` or the stdlib
`unittest` (this repo was built and verified offline with `unittest`,
since `pytest` wasn't installable without network access — both are
fully compatible with the `unittest.TestCase` classes used here).

```bash
python -m unittest discover -s tests -v
```

The test suite is deliberately organized around **what could actually go
wrong**, not just "does the code run":

- **`test_data.py`** — reproducibility (same seed → same data), no
  time-leakage in the train/test split, value bounds (ratings 1-5, watch_pct
  0-1), cold-start users are genuinely sparse.
- **`test_candidate_generation.py`** — retrievers never recommend
  already-seen items, ALS gracefully returns nothing for cold-start users
  (defers to other retrievers rather than crashing or guessing), scores are
  bounded, the multi-source merge de-duplicates correctly.
- **`test_ranking.py`** — feature table has every required column, the
  training table contains *both* positive and negative labels (this caught
  a real bug — see below), predicting before fitting raises clearly instead
  of silently returning garbage.
- **`test_rerank.py`** — MMR at `lambda=1.0` degrades exactly to pure
  relevance ranking (a property-based sanity check on the math), a
  near-duplicate item is demonstrably demoted when diversity is weighted
  in, exploration never reintroduces an excluded item.
- **`test_evaluation.py`** — every metric is checked against a **hand-computed
  expected value**, not just "doesn't crash" (e.g. NDCG of a perfectly-ordered
  list must equal exactly 1.0).
- **`test_pipeline.py`** — full integration tests including the two
  cold-start code paths (graceful degradation vs. hard fallback), duplicate
  -free output, `k` larger than the candidate pool doesn't crash, latency is
  recorded.

### Two real bugs this test suite caught while building the repo

Worth being able to narrate in an interview — "how do you know your tests
are actually good" is a fair follow-up question, and "here's a bug they
caught" is a better answer than "we have 100% coverage":

1. **NaN labels from an empty-Series pandas assignment.** `neg_rows["label"]
   = pd.Series(dtype=float)` on a non-empty DataFrame aligns by index and
   NaN-fills every row, not just the (zero) rows in the empty Series. Silent,
   would have poisoned every GBM training run with `ValueError: Input y
   contains NaN` — caught immediately by `test_model_fits_and_predicts_in_valid_range`.
2. **Train/serve skew that ate every positive label.** Candidate retrievers
   correctly exclude already-watched items at serving time — but the first
   version of `build_training_table` reused that same serving-time
   `recommend()` call, which meant the positive item a user actually watched
   was *always* filtered out of its own candidate pool before the ranker ever
   saw it. `test_training_table_has_positive_and_negative_labels` failed with
   zero positives, which led directly to adding the `include_seen` flag
   described above. This is a named, real failure mode in production
   recommenders, not a contrived example.

## Expected output

Running `python run_codelab.py` end-to-end (1,500 users / 400 items / 25k
interactions) produces something like:

```
training table: 88292 rows (17719 positive, 70573 negative)
feature importances: {'collaborative_filtering': 0.881, 'content_based': 0.035,
                       'popularity': 0.047, 'n_sources': 0.006,
                       'days_since_release': 0.006, 'user_history_len': 0.025}

Evaluated on 1289 users with held-out future interactions
  precision@k                 : 0.031
  recall@k                    : 0.074
  ndcg@k                      : 0.062
  intra_list_diversity        : 0.871
  catalog_coverage            : 0.910
```

**Why precision@10 ≈ 0.03 is a reasonable result, not a bug**: with 400
items and each test user holding out only a handful of future interactions,
random guessing would score close to 0. The number that actually matters is
the **lift over the popularity baseline** — the notebook computes this
comparison directly (Section 5) because "is personalization worth the
complexity" is exactly the question a staff reviewer asks before approving
a new ranking model.

## From prototype to production (what would change)

Explicitly naming these is itself a good interview answer to "what's
missing":

- **Candidate generation**: swap TF-IDF for neural (two-tower / sentence
  embeddings) item vectors; swap from-scratch ALS for `implicit` or a
  DNN-based retrieval model; add approximate nearest-neighbor search
  (FAISS/ScaNN) once the catalog is too large for exact scoring.
- **Ranking**: swap `GradientBoostingRegressor` for LightGBM with a
  `lambdarank`/`rank_xendcg` objective (list-wise, directly optimizes
  NDCG); add hundreds more features (device type, time of day, session
  context); move to a two-stage ranker (lightweight pre-ranker to cut
  candidates further, heavy final ranker on the survivors).
- **Serving**: the `serving.py` FastAPI app is real, runnable code — add a
  Redis cache in front of it (recommendation lists are stable for
  seconds-to-minutes), a feature store (e.g. Feast) instead of computing
  features inline, and horizontal autoscaling behind a load balancer.
- **Evaluation**: this repo only does offline eval. Production needs online
  A/B testing infrastructure, interleaving experiments, and guardrail
  metrics (e.g. "did diversity go up but total watch-time go down").
- **Feedback loop mitigation**: the epsilon-greedy exploration here is
  intentionally the simplest possible version; production systems use
  contextual bandits or Thompson sampling with real uncertainty estimates.
- **Multi-objective ranking**: this repo optimizes a single label
  (`watch_pct`). Real systems blend multiple objectives (completion,
  explicit rating, add-to-list, subscription retention) — usually as a
  weighted combination or a separate model per objective merged at
  serving time.

See **`docs/ARCHITECTURE.md`** for the full staff-level design document:
capacity estimates, data flow, scaling strategy, and a structured list of
edge cases with how this implementation handles (or explicitly doesn't
handle) each one.
