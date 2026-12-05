import numpy as np
from fastapi.testclient import TestClient

from digits_mlops import api


class FakeSession:
    def run(self, _, inputs):
        batch = len(inputs["images"])
        result = np.zeros((batch, 10), dtype=np.float32)
        result[:, 3] = 2.0
        return [result]


def test_health_and_predict(monkeypatch):
    monkeypatch.setattr(api, "get_session", lambda: FakeSession())
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_KEY_FILE", raising=False)
    client = TestClient(api.app)
    assert client.get("/health").json()["status"] == "ok"
    response = client.post("/predict", json={"images": [[[0] * 8 for _ in range(8)]]})
    assert response.status_code == 200
    assert response.json()["classes"] == [3]
    assert response.json()["confidence"][0] > 0.4


def test_reject_invalid_shape_and_unauthorized(monkeypatch):
    monkeypatch.setattr(api, "get_session", lambda: FakeSession())
    monkeypatch.setenv("API_KEY", "test-secret")
    monkeypatch.delenv("API_KEY_FILE", raising=False)
    client = TestClient(api.app)
    images = [[[0] * 8 for _ in range(8)]]
    assert client.post("/predict", json={"images": images}).status_code == 401
    assert (
        client.post("/predict", headers={"X-API-Key": "test-secret"}, json={"images": [[1, 2]]})
        .status_code
        == 422
    )
