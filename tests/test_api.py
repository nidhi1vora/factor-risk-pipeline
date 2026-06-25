from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_root():
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_factor_loadings_known_ticker():
    resp = client.get("/factor-loadings/AAPL")
    assert resp.status_code == 200
    body = resp.json()
    assert "beta_FF_Mkt-RF" in body


def test_factor_loadings_unknown_ticker():
    resp = client.get("/factor-loadings/NOTATICKER")
    assert resp.status_code == 404


def test_demo_portfolio():
    resp = client.get("/demo-portfolio?n=10")
    assert resp.status_code == 200
    weights = resp.json()
    assert len(weights) == 10
    assert abs(sum(weights.values()) - 1.0) < 1e-3


def test_risk_decomposition_post():
    resp = client.post("/risk-decomposition", json={"weights": {"AAPL": 0.5, "MSFT": 0.5}})
    assert resp.status_code == 200
    body = resp.json()
    assert body["n_positions"] == 2
    assert abs(body["pct_factor"] + body["pct_idio"] - 1.0) < 1e-6


def test_risk_decomposition_empty_weights_rejected():
    resp = client.post("/risk-decomposition", json={"weights": {}})
    assert resp.status_code == 400
