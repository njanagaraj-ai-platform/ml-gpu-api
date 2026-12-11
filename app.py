"""Serve the latest Fashion-MNIST model from MLflow over HTTP."""

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated

import mlflow.pytorch
import torch
from fastapi import FastAPI, HTTPException, Request, Response
from mlflow import MlflowClient
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

# Training registers each run as a new version of this model.
NAME = "fashion-mnist"
# Fashion-MNIST's labels, in order: https://github.com/zalandoresearch/fashion-mnist#labels
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
RETRY_SECONDS = 5

# uvicorn sets up this logger, so its messages show in the container's log.
log = logging.getLogger("uvicorn.error")

# Prometheus counts errors as requests with a 5xx status.
REQUESTS = Counter("http_requests_total", "HTTP requests answered", ["method", "path", "status"])
DURATION = Histogram("http_request_duration_seconds", "Time taken to answer an HTTP request", ["method", "path"])

Pixel = Annotated[int, Field(ge=0, le=255)]
Row = Annotated[list[Pixel], Field(min_length=28, max_length=28)]


class PredictRequest(BaseModel):
    image: Annotated[list[Row], Field(min_length=28, max_length=28, description="28 rows of 28 grey values, 0 to 255")]


def load_latest():
    """Load the newest version of the registered model, and return it with its version number."""
    versions = MlflowClient().search_model_versions(f"name='{NAME}'")
    if not versions:
        raise LookupError(f"MLflow has no {NAME} model yet. Run the training first.")
    # The server sends version numbers as text.
    version = max(int(v.version) for v in versions)
    # Training saves the model with torch.export, which fixes it in eval mode. The loaded model has no eval().
    return mlflow.pytorch.load_model(f"models:/{NAME}/{version}"), version


async def load_until_ready():
    """Load the model, and keep trying while MLflow is down or has no model."""
    while True:
        try:
            app.state.model, app.state.version = await asyncio.to_thread(load_latest)
        # MLflow and torch raise many kinds of error. Log each one and retry, so the loader never stops silently.
        except Exception as error:  # noqa: BLE001
            log.warning("Could not load the model, trying again in %s seconds: %s", RETRY_SECONDS, error)
            await asyncio.sleep(RETRY_SECONDS)
        else:
            log.info("Loaded version %s of the %s model", app.state.version, NAME)
            return


@asynccontextmanager
async def lifespan(app):
    # Load in the background, so the service answers /health while MLflow is down.
    task = asyncio.create_task(load_until_ready())
    yield
    task.cancel()


# Behind nginx the service sees neither HTTPS nor port 8443, so a redirect from /health/ to /health would point to the
# wrong address. Answer 404 instead.
app = FastAPI(title="Fashion-MNIST model service", lifespan=lifespan, redirect_slashes=False)
app.state.model = None
app.state.version = None


@app.middleware("http")
async def record_metrics(request: Request, call_next):
    start = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        # Label by route, not by the raw path, so unknown paths can't add new time series.
        route = request.scope.get("route")
        path = route.path if route else "other"
        REQUESTS.labels(request.method, path, str(status)).inc()
        DURATION.labels(request.method, path).observe(time.perf_counter() - start)


@app.post("/predict")
def predict(request: PredictRequest):
    """Return the clothing class the model sees in one 28 by 28 greyscale image."""
    model, version = app.state.model, app.state.version
    if model is None:
        raise HTTPException(503, "The model is not loaded yet")
    # Training scaled each pixel to between 0 and 1.
    pixels = torch.tensor(request.image, dtype=torch.float32).div(255).reshape(1, 1, 28, 28)
    with torch.no_grad():
        label = model(pixels).argmax(1).item()
    return {"label": label, "class": CLASSES[label], "model_version": version}


@app.get("/health")
def health(response: Response):
    """Say whether the model is loaded, and which version. Answers 503 until it is."""
    if app.state.model is None:
        response.status_code = 503
    return {"model_loaded": app.state.model is not None, "model_version": app.state.version}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
