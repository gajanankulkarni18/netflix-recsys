"""
serving.py
----------
Reference FastAPI serving layer.

NOTE ON THIS SANDBOX: fastapi/uvicorn aren't installed in this offline
environment (no network access to pip install), so this module is not
covered by the automated test suite. It IS correct, idiomatic FastAPI and
will run as-is once you `pip install fastapi uvicorn` locally (see
requirements.txt). Treat this file as the "how would you actually expose
this as a service" answer to a system design interview.

Talking points this file is designed to let you speak to:
  - Request/response schema validation (pydantic) -> catches bad input
    before it reaches the model, standard practice for any ML service.
  - Separation of "model serving" from "model training" -- this process
    loads pre-trained artifacts, it never trains online in the request path.
  - A /health endpoint for k8s liveness/readiness probes.
  - Structured logging with latency, so p50/p95/p99 dashboards can be
    built straight from log aggregation (or swap to a metrics client
    like `prometheus_client` for real counters/histograms).
  - Where a cache (Redis) and a feature store (e.g. Feast) would sit in
    a real deployment -- called out in comments at the integration points.
"""
from __future__ import annotations

import logging
import time
from typing import List, Optional

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError as exc:  # pragma: no cover - offline sandbox has no fastapi
    raise ImportError(
        "fastapi/pydantic not installed in this environment. "
        "Run `pip install fastapi uvicorn pydantic` to use this module locally."
    ) from exc

from .pipeline import RecommendationPipeline

logger = logging.getLogger("recsys.serving")


class RecommendationRequest(BaseModel):
    user_id: int
    k: int = Field(default=10, ge=1, le=50)
    current_day: Optional[int] = None


class RecommendationItem(BaseModel):
    item_id: int
    score: float


class RecommendationResponse(BaseModel):
    user_id: int
    items: List[RecommendationItem]
    source: str
    latency_ms: float


def create_app(pipeline: RecommendationPipeline) -> "FastAPI":
    """Factory so tests/other processes can inject a pre-built pipeline
    instead of the module reaching out to global state (dependency
    injection -- makes this testable with FastAPI's TestClient without
    spinning up a real model load).
    """
    app = FastAPI(title="Netflix-style Recommendation Service", version="0.1.0")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/v1/recommendations", response_model=RecommendationResponse)
    def recommend(req: RecommendationRequest):
        t0 = time.perf_counter()
        try:
            # Cache integration point: in production, check a Redis cache
            # keyed on (user_id, k, model_version, day_bucket) here first --
            # recommendation lists are commonly cached for seconds-to-minutes
            # since taste doesn't change request-to-request.
            result = pipeline.recommend(req.user_id, k=req.k, current_day=req.current_day)
        except Exception:
            logger.exception("recommendation failed user_id=%s", req.user_id)
            raise HTTPException(status_code=500, detail="internal recommendation error")

        latency_ms = (time.perf_counter() - t0) * 1000
        logger.info(
            "user_id=%s k=%s source=%s n_items=%s latency_ms=%.2f",
            req.user_id, req.k, result.source, len(result.item_ids), latency_ms,
        )
        return RecommendationResponse(
            user_id=result.user_id,
            items=[RecommendationItem(item_id=i, score=s) for i, s in zip(result.item_ids, result.scores)],
            source=result.source,
            latency_ms=latency_ms,
        )

    return app


# Example local run (uncomment and adapt after `pip install fastapi uvicorn`):
#
#   import uvicorn
#   from recsys.data import generate_dataset, time_based_split
#   from recsys.candidate_generation import ...  # build pipeline as in run_codelab.py
#   app = create_app(pipeline)
#   uvicorn.run(app, host="0.0.0.0", port=8000)
#
# Then: curl -X POST localhost:8000/v1/recommendations -d '{"user_id": 42, "k": 10}'
