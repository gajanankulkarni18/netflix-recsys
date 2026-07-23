# Deployment Guide

This covers three levels, in the order you'd actually do them: **run
locally** → **containerize** → **deploy somewhere reachable over the
internet** → **test the live deployment**, not just the code.

## 1. Run locally (no Docker)

```bash
pip install -r requirements.txt

# Train once -- writes models/pipeline.pkl. This is the "batch training
# job" step; it never runs again on every request.
python train.py

# Start the service
uvicorn app:app --host 0.0.0.0 --port 8000 --reload   # --reload for local dev only

# In another terminal:
curl http://localhost:8000/health
curl -X POST http://localhost:8000/v1/recommendations \
     -H "Content-Type: application/json" \
     -d '{"user_id": 42, "k": 10}'
```

`app.py` loads `models/pipeline.pkl` **once at process startup**. If you
retrain (`python train.py` again), restart the uvicorn process to pick up
the new artifact — this repo doesn't hot-reload models, which is itself
worth naming as a limitation if asked.

## 2. Containerize

```bash
docker build -t netflix-recsys .
docker run -p 8000:8000 netflix-recsys

# same curl commands as above, service is now running inside a container
```

The `Dockerfile` trains the model **at image build time** (`RUN python
train.py ...`), so the resulting image is self-contained — no separate
volume or startup step needed to get a working model. This is a
deliberate codelab simplification; see the comment in the Dockerfile
about why a real pipeline would train in a separate, gated CI job
instead of inside the image build.

## 3. Deploy somewhere reachable over the internet

**Free-tier landscape changed a lot in the last two years** — Railway
and Fly.io both dropped their free tiers (Railway in 2023; Fly.io in
2024, now just a short trial). As of mid-2026, **Render** is the option
with a genuinely permanent free tier for a containerized web service, so
that's what's detailed below. Hugging Face Spaces' Docker SDK has also
reportedly been shifting toward paid-only very recently — check
huggingface.co/pricing yourself before counting on it being free. Given
how quickly this shifts, verify current terms on each platform's pricing
page before committing.

### Option A: Render (recommended free option)

1. Push this repo to a GitHub repository.
2. On [render.com](https://render.com), create a new **Web Service**,
   connect the repo, and choose **Docker** as the environment (Render
   detects the `Dockerfile` automatically).
3. Set the instance type to the free plan. No credit card required.
4. Deploy. Render builds the Docker image (running `train.py` as part of
   the build, per the Dockerfile) and starts the container.
5. Render gives you a public URL like `https://your-service.onrender.com`.

**Free-tier caveat that matters for testing**: the free plan spins the
service down after ~15 minutes of inactivity and takes ~30-50 seconds to
wake on the next request. Your first `smoke_test_live.py` run after an
idle period will see a slow (or timed-out) health check — that's the
platform, not a bug in this code. Increase `--timeout` or just hit
`/health` once manually first to "wake" it before running the full
smoke test.

### Option B: Any VM you already have (EC2/GCP/local machine/Raspberry Pi)

```bash
docker build -t netflix-recsys .
docker run -d -p 8000:8000 --restart unless-stopped netflix-recsys
```
Put a reverse proxy (nginx/Caddy) in front for TLS if it's actually
public-facing. This is the option to reach for if you want a stable URL
with no cold-start sleep and don't mind managing the box yourself.

### Option C: Kubernetes (if you want to practice the staff-interview-relevant version)

Even without a real cluster, it's worth being able to sketch a
`Deployment` + `Service` + `HorizontalPodAutoscaler` for this container,
since that's usually where the system-design conversation goes next:
readiness probe hitting `/health`, resource requests/limits sized from a
quick local load test (see below), and horizontal scaling driven by CPU
or request-latency metrics rather than a single beefy replica.

## 4. Test the LIVE deployment (not just the code)

`tests/` in this repo is an **in-process** test suite — it imports
`recsys` directly and never touches the network. That tells you the
*logic* is correct. It does not tell you the *deployment* works: a
missing environment variable, a Dockerfile that doesn't copy the model
file, a port mismatch, or a cold-start timeout would all pass every unit
test and still leave you with a broken live service. That's why this
repo ships a second script for exactly that purpose.

```bash
python smoke_test_live.py --url http://localhost:8000
# or, against a real deployment:
python smoke_test_live.py --url https://your-service.onrender.com
```

It checks, over real HTTP:
- `/health` returns 200 quickly
- a normal recommendation request returns a valid, non-empty, deduplicated list
- a cold-start `user_id` degrades gracefully instead of erroring
- invalid input (`k` out of bounds, missing fields) is rejected with 422,
  not 500 or a silent wrong answer
- a rough p50/p95 latency reading across a small burst of sequential calls

Run this **after every deploy**, not just once — it's the fast, honest
answer to "how do you know the deployment actually works" in an
interview, distinct from "how do you know the code is correct" (that's
what `tests/` is for).

### Going further: real load testing

`smoke_test_live.py`'s latency check is a sanity check, not a load test
— it's 20 *sequential* requests, so it tells you nothing about
concurrency or throughput. For an actual load test, a common
open-source, free-tier-friendly choice is **Locust** (`pip install
locust`):

```python
# locustfile.py
from locust import HttpUser, task, between

class RecUser(HttpUser):
    wait_time = between(0.1, 1)

    @task
    def get_recommendations(self):
        self.client.post("/v1/recommendations", json={"user_id": 42, "k": 10})
```
```bash
pip install locust
locust -f locustfile.py --host https://your-service.onrender.com
# opens a web UI at localhost:8089 to configure concurrent users and ramp-up
```

This is the tool to reach for if an interviewer asks "how would you find
this service's breaking point" — Locust gives you requests/sec and
p50/p95/p99 under configurable concurrent load, which is the real answer
to a capacity-planning question, not a guess from the sequential smoke
test above.

## 5. What's still missing for a genuinely production deployment

Naming these explicitly is itself a good interview answer to "what would
you add before this goes live for real":

- **CI/CD**: this repo has no pipeline that runs `tests/` automatically
  on every push before deploying. Any of GitHub Actions / GitLab CI /
  CircleCI (all have usable free tiers for public or small private repos)
  would gate deploys on the test suite passing.
- **Model versioning and rollback**: `models/pipeline.pkl` baked into the
  image means rolling back a bad model means rolling back the whole image
  build. A real system separates model artifact storage (versioned, in a
  registry or object store) from the service image so you can pin/roll
  back the model independently of the code.
- **Observability**: structured logs exist (`logger.info(...)` in
  `serving.py`), but there's no metrics export (Prometheus/StatsD) or
  tracing. At minimum you'd want request rate, error rate, and latency
  percentiles as dashboards, not just log lines.
- **Secrets/config management**: `MODEL_PATH` is the only env var here;
  a real deployment would also need config for allowed origins (CORS),
  rate limiting, and any auth in front of the API.
- **Online evaluation**: this whole guide tests that the service *works*,
  not that the *recommendations are good* in production. That requires
  logging serving-time recommendations and eventual outcomes, then
  running the offline-style metrics from `evaluation.py` against live
  data on a schedule, plus real A/B testing infrastructure — see
  `docs/ARCHITECTURE.md` section 6 for the fuller discussion.
