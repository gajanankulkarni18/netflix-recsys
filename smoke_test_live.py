"""
smoke_test_live.py
-------------------
Integration tests against a RUNNING server (local uvicorn, Docker
container, or a deployed URL) -- as opposed to tests/test_pipeline.py,
which imports the pipeline in-process and never touches the network.

This is the script to run after every deploy, and the thing to point at
in an interview when asked "how do you know your deployment actually
works" versus "how do you know your code is correct" (those are two
different questions with two different test suites).

Usage:
    python train.py                                   # once, locally
    uvicorn app:app --port 8000 &                      # start the server
    python smoke_test_live.py                          # test localhost
    python smoke_test_live.py --url https://your-deployed-service.com
"""
from __future__ import annotations

import argparse
import sys
import time

import requests


def check(name: str, condition: bool, detail: str = "") -> bool:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}" + (f" -- {detail}" if detail and not condition else ""))
    return condition


def main():
    parser = argparse.ArgumentParser(description="Smoke-test a running recommendation service.")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args()
    base = args.url.rstrip("/")

    results = []

    # 1. Health check -- the first thing a load balancer / k8s probe checks.
    try:
        t0 = time.perf_counter()
        r = requests.get(f"{base}/health", timeout=args.timeout)
        latency = (time.perf_counter() - t0) * 1000
        results.append(check("health endpoint returns 200", r.status_code == 200, f"got {r.status_code}"))
        results.append(check("health check latency < 500ms", latency < 500, f"{latency:.0f}ms"))
    except requests.RequestException as e:
        results.append(check("health endpoint reachable", False, str(e)))
        print("\nServer unreachable -- is it running? (`uvicorn app:app --port 8000`)")
        sys.exit(1)

    # 2. A normal, well-formed request.
    r = requests.post(f"{base}/v1/recommendations", json={"user_id": 1, "k": 10}, timeout=args.timeout)
    results.append(check("recommendations endpoint returns 200", r.status_code == 200, f"got {r.status_code}"))
    if r.status_code == 200:
        body = r.json()
        results.append(check("response has non-empty items list", len(body.get("items", [])) > 0))
        results.append(check("returned <= k items", len(body.get("items", [])) <= 10))
        item_ids = [it["item_id"] for it in body.get("items", [])]
        results.append(check("no duplicate items in response", len(item_ids) == len(set(item_ids))))
        results.append(check("source field present", body.get("source") in {"personalized", "cold_start_fallback"}))

    # 3. Edge case: a user_id that (almost certainly) has no history --
    # the service must degrade gracefully, never 500.
    r = requests.post(f"{base}/v1/recommendations", json={"user_id": 999_999_999, "k": 10}, timeout=args.timeout)
    results.append(check("cold-start user_id does not error", r.status_code == 200, f"got {r.status_code}"))

    # 4. Input validation: k out of allowed bounds should be REJECTED by
    # the API layer (422), not silently clamped or crashed on.
    r = requests.post(f"{base}/v1/recommendations", json={"user_id": 1, "k": 999999}, timeout=args.timeout)
    results.append(check("oversized k is rejected with 422", r.status_code == 422, f"got {r.status_code}"))

    r = requests.post(f"{base}/v1/recommendations", json={"user_id": 1, "k": 0}, timeout=args.timeout)
    results.append(check("k=0 is rejected with 422", r.status_code == 422, f"got {r.status_code}"))

    # 5. Malformed request body.
    r = requests.post(f"{base}/v1/recommendations", json={"k": 10}, timeout=args.timeout)  # missing user_id
    results.append(check("missing required field is rejected with 422", r.status_code == 422, f"got {r.status_code}"))

    # 6. Basic latency sanity check under a small burst of sequential
    # requests -- not a real load test (see docs/DEPLOYMENT.md for that),
    # just a fast signal that nothing degrades wildly on repeat calls.
    latencies = []
    for _ in range(20):
        t0 = time.perf_counter()
        requests.post(f"{base}/v1/recommendations", json={"user_id": 1, "k": 10}, timeout=args.timeout)
        latencies.append((time.perf_counter() - t0) * 1000)
    p50 = sorted(latencies)[len(latencies) // 2]
    p95 = sorted(latencies)[int(len(latencies) * 0.95)]
    print(f"[INFO] latency over 20 sequential requests: p50={p50:.0f}ms p95={p95:.0f}ms")
    results.append(check("p95 latency < 1000ms", p95 < 1000, f"{p95:.0f}ms"))

    print()
    passed, total = sum(results), len(results)
    print(f"{passed}/{total} checks passed")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
