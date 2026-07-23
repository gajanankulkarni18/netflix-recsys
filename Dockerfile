# Multi-stage-ish, but kept simple and readable for a codelab: one slim
# Python image, install deps, train once at build time so the image
# ships with a ready model (no cold-start training on container boot).
FROM python:3.12-slim

WORKDIR /app

# Install dependencies first (separate layer -> only re-installs when
# requirements.txt changes, not on every code edit -- standard Docker
# layer-caching practice).
COPY requirements.txt .
RUN pip install --no-cache-dir \
    numpy pandas scipy scikit-learn fastapi "uvicorn[standard]" pydantic

COPY src/ ./src/
COPY train.py app.py ./

# Bake a trained model into the image at build time. In a real pipeline
# this step would instead be a separate CI job that trains, validates
# offline metrics against a gate, and only THEN publishes the artifact
# this Dockerfile would COPY in -- baking training into the image build
# is a codelab simplification, not a production pattern.
RUN python train.py --n-users 1500 --n-items 400 --n-interactions 25000 --out models/pipeline.pkl

EXPOSE 8000
ENV MODEL_PATH=models/pipeline.pkl

# --workers 1: this repo's pipeline object isn't proven thread-safe for
# concurrent mutation (it doesn't mutate itself during recommend(), but
# treat that as worth re-verifying, not assuming, before raising worker
# count). Scale out via multiple container replicas behind a load
# balancer instead of multiple in-process workers, at least initially.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
