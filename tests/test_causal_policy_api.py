import numpy as np
import torch
from fastapi.testclient import TestClient
from src.train_and_eval_cate import CFRNet, compute_rbf_mmd
from app.main import app

def test_cfrnet_forward_and_mmd_loss():
    model = CFRNet(in_dim=20, hidden_dim=64, rep_dim=32)
    x = torch.randn(16, 20)
    y0, y1, phi = model(x)
    assert y0.shape == (16,)
    assert y1.shape == (16,)
    assert phi.shape == (16, 32)
    mmd = compute_rbf_mmd(phi[:8], phi[8:])
    assert float(mmd.item()) >= 0.0

def test_causal_policy_api_endpoints():
    with TestClient(app) as client:
        r_h = client.get("/health")
        assert r_h.status_code == 200
        assert r_h.json()["status"] == "healthy"
        assert r_h.json()["input_dim"] == 20

        # 1) Single CATE prediction
        sample = [0.5] * 20
        r_c = client.post("/predict/cate", json={"features": sample})
        assert r_c.status_code == 200
        body = r_c.json()
        assert "cate_uplift" in body
        assert body["recommended_action"] in ("TREAT", "DO_NOT_TREAT")

        # 2) Batch budget-constrained policy allocation (30% of 10 = max 3 treated)
        rng = np.random.default_rng(42)
        batch = rng.normal(0, 1, size=(10, 20)).tolist()
        r_p = client.post(
            "/policy/allocate",
            json={"candidates": batch, "budget_fraction": 0.30, "min_uplift_threshold": 0.0},
        )
        assert r_p.status_code == 200
        p_body = r_p.json()
        assert p_body["total_candidates"] == 10
        assert p_body["treated_count"] <= 3
        for d in p_body["decisions"]:
            if d["action"] == "TREAT":
                assert d["cate_uplift"] > 0.0
