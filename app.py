"""
app.py
------
The process uvicorn actually runs. Loads the pre-trained pipeline
artifact ONCE at startup (not per-request -- see train.py for why
training and serving are separate processes) and exposes it via the
FastAPI app built in src/recsys/serving.py.

Local run:
    python train.py                              # writes models/pipeline.pkl
    uvicorn app:app --host 0.0.0.0 --port 8000    # starts the service

Then:
    curl http://localhost:8000/health
    curl -X POST http://localhost:8000/v1/recommendations \\
         -H "Content-Type: application/json" \\
         -d '{"user_id": 42, "k": 10}'

MODEL_PATH env var overrides the default models/pipeline.pkl location
(used by the Dockerfile, and useful if you keep multiple model versions
on disk and want to switch which one is served without a code change).
"""
import logging
import os
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from recsys.serving import create_app

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("recsys.app")

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "models/pipeline.pkl"))

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"No trained model found at {MODEL_PATH}. Run `python train.py` first "
        f"to produce it (or set MODEL_PATH to point at an existing artifact)."
    )

logger.info("loading pipeline artifact from %s", MODEL_PATH)
with open(MODEL_PATH, "rb") as f:
    pipeline = pickle.load(f)
logger.info("pipeline loaded: %d users, %d items in history index", len(pipeline.user_history), len(pipeline.items))

app = create_app(pipeline)
