import numpy as np
import pytest
from fastapi.testclient import TestClient
import api.app as app_module

class DummyModel:
    def predict(self, X):
        
        return np.array([123.45])

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, "model", DummyModel())
    
    return TestClient(app_module.app)

def test_predict_ok(client):
    payload = {
        "latitude": 51.5111,
        "longitude": -0.19825,
        "accommodates": 2,
        "bathrooms": 1.0,
        "bedrooms": 1.0,
        "beds": 1.0,
        "minimum_nights": 4.0,
        "neighbourhood_cleansed": "Kensington and Chelsea",
        "property_type": "Entire rental unit",
        "room_type": "Entire home/apt"
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    assert resp.json()["predicted_price"] == 123.45

def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["model_loaded"] is True