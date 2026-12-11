import asyncio
import json
from pathlib import Path

import mlflow
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from mlflow.models import ModelSignature
from mlflow.types import Schema, TensorSpec
from prometheus_client import REGISTRY

import app as service

FLOAT = np.dtype("float32")
ANKLE_BOOT = json.loads((Path(__file__).parents[1] / "examples" / "ankle-boot.json").read_text())


class FakeModel(torch.nn.Module):
    """Always answers class 9, ankle boot, and keeps the last input it saw."""

    def forward(self, x):
        self.seen = x
        return torch.eye(10)[9].expand(len(x), 10)


@pytest.fixture
def client():
    # Outside a `with` block the client skips the app's startup, so the tests need no MLflow server.
    return TestClient(service.app)


@pytest.fixture(autouse=True)
def unload_model():
    # Set app.state directly: monkeypatch deletes an attribute it can't find in the object's __dict__.
    yield
    service.app.state.model = service.app.state.version = None


@pytest.fixture
def model():
    service.app.state.model, service.app.state.version = FakeModel(), 3
    return service.app.state.model


def test_predict_returns_the_class(client, model):
    response = client.post("/predict", json=ANKLE_BOOT)

    assert response.status_code == 200
    assert response.json() == {"label": 9, "class": "Ankle boot", "model_version": 3}
    # The same shape and scale as the images training used.
    assert model.seen.shape == (1, 1, 28, 28)
    assert 0 <= model.seen.min() and model.seen.max() <= 1


@pytest.mark.parametrize(
    "image",
    [
        [[0] * 28] * 27,
        [[0] * 27] * 28,
        [[256] * 28] * 28,
        [[-1] * 28] * 28,
        [[0.5] * 28] * 28,
    ],
    ids=["27 rows", "27 columns", "pixel over 255", "negative pixel", "fraction"],
)
def test_predict_rejects_a_bad_image(client, model, image):
    assert client.post("/predict", json={"image": image}).status_code == 422


def test_without_a_model_predict_and_health_answer_503(client):
    assert client.post("/predict", json=ANKLE_BOOT).status_code == 503

    response = client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"model_loaded": False, "model_version": None}


def test_health_names_the_loaded_version(client, model):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"model_loaded": True, "model_version": 3}


@pytest.mark.parametrize("path", ["/health/", "/metrics/"])
def test_a_trailing_slash_gets_404_not_a_redirect(client, model, path):
    assert client.get(path, follow_redirects=False).status_code == 404


def count(path, status, method="GET"):
    labels = {"method": method, "path": path, "status": status}
    return REGISTRY.get_sample_value("http_requests_total", labels) or 0


def test_metrics_count_requests_by_route(client, model):
    before = count("/predict", "200", "POST"), count("other", "404")

    client.post("/predict", json=ANKLE_BOOT)
    client.get("/no-such-page")

    assert (count("/predict", "200", "POST"), count("other", "404")) == (before[0] + 1, before[1] + 1)
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "http_request_duration_seconds_bucket" in response.text


def test_load_until_ready_retries_until_mlflow_answers(monkeypatch):
    attempts = []

    def load_latest():
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("MLflow is down")
        return "model", 7

    monkeypatch.setattr(service, "load_latest", load_latest)
    monkeypatch.setattr(service, "RETRY_SECONDS", 0)

    asyncio.run(service.load_until_ready())

    assert len(attempts) == 3
    assert (service.app.state.model, service.app.state.version) == ("model", 7)


def test_load_latest_takes_the_newest_version(monkeypatch, tmp_path):
    # MLflow in a local folder stands in for the server. MLflow 3 refuses a folder unless this is set.
    # The folder must not exist yet, or MLflow skips creating its default experiment.
    monkeypatch.setenv("MLFLOW_TRACKING_URI", (tmp_path / "mlruns").as_uri())
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    with pytest.raises(LookupError):
        service.load_latest()

    for bias in (0.0, 1.0):
        layer = torch.nn.Linear(1, 1)
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.constant_(layer.bias, bias)
        with mlflow.start_run():
            # MLflow saves the model with torch.export, which needs an example input and tensor shapes. Training gives
            # two images, and has scipy to work out the shapes.
            mlflow.pytorch.log_model(
                layer,
                name="model",
                input_example=torch.zeros(2, 1).numpy(),
                signature=ModelSignature(Schema([TensorSpec(FLOAT, (-1, 1))]), Schema([TensorSpec(FLOAT, (-1, 1))])),
                registered_model_name=service.NAME,
            )

    model, version = service.load_latest()

    assert version == 2
    assert model(torch.zeros(1, 1)).item() == 1.0
