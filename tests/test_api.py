import pytest
from fastapi.testclient import TestClient

from app import main
from tft_advisor.advisor import Advisor


@pytest.fixture()
def client(bundle, monkeypatch):
    monkeypatch.setattr(main, "_advisor", Advisor(bundle))
    return TestClient(main.app)


def test_catalog_and_metrics(client):
    cat = client.get("/api/catalog").json()
    assert "Carry Focus" in cat["augments"] and cat["comps"]
    assert "early_game" in client.get("/api/metrics").json()


def test_rank_augments_endpoint(client):
    r = client.post("/api/augments/rank", json={"offered": ["Carry Focus", "Glass Cannon"], "items": ["Infinity Edge"]})
    assert r.status_code == 200
    results = r.json()["results"]
    assert results[0]["augment"] == "Carry Focus"


def test_builds_endpoint(client):
    r = client.post("/api/builds", json={"augments": ["Critical Focus"], "items": ["Infinity Edge"], "top_n": 2})
    assert r.status_code == 200 and len(r.json()["results"]) == 2


def test_unknown_values_are_422(client):
    r = client.post("/api/augments/rank", json={"offered": ["Made Up"]})
    assert r.status_code == 422


def test_index_served(client):
    assert "TFT Advisor" in client.get("/").text
