import os
os.environ["MODEL_PATH"] = "models/v1/model.joblib"
from fastapi.testclient import TestClient
from serving.app import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_predict_wrong_size():
    assert client.post("/predict", json={"features": [1.0]}).status_code == 400