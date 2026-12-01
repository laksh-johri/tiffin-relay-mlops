from fastapi.testclient import TestClient
import numpy as np
import app.main as service

client = TestClient(service.app)


class ConstantModel:
    def predict(self, frame):
        return np.array([42.0])


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_prediction_and_exact_schema(monkeypatch):
    monkeypatch.setattr(service, "_model", ConstantModel())
    payload = {"distance_km": 4.2, "tiffins": 12, "handovers": 1, "wait_at_station_min": 8, "rider_age": 30, "temp_c": 31, "transport": "bicycle", "route_zone": "Central"}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json()["prediction"] == 42.0
    assert client.post("/predict", json={**payload, "unexpected": 1}).status_code == 422


def test_client_bounds_rejected():
    payload = {"distance_km": 4.2, "tiffins": 12, "handovers": 1, "wait_at_station_min": 8, "rider_age": 30, "temp_c": 31, "transport": "bicycle", "route_zone": "Central"}
    assert client.post("/predict", json={**payload, "distance_km": 36}).status_code == 422
    assert client.post("/predict", json={**payload, "tiffins": 2}).status_code == 422


def test_home_page_is_served():
    response = client.get("/")
    assert response.status_code == 200
    assert "Tiffin delivery time predictor" in response.text
