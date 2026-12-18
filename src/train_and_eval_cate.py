import json
import time
import yaml
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.linear_model import LogisticRegression
from xgboost import XGBRegressor
from src.causal_dgp import generate_confounded_causal_dataset

class CFRNet(nn.Module):
    """Counterfactual Regression Network (TARNet + Linear MMD Representation Balancing)."""
    def __init__(self, in_dim: int, hidden_dim: int = 128, rep_dim: int = 64):
        super().__init__()
        self.rep = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, rep_dim),
            nn.ELU(),
        )
        self.head0 = nn.Sequential(nn.Linear(rep_dim, rep_dim // 2), nn.ELU(), nn.Linear(rep_dim // 2, 1))
        self.head1 = nn.Sequential(nn.Linear(rep_dim, rep_dim // 2), nn.ELU(), nn.Linear(rep_dim // 2, 1))

    def forward(self, x):
        phi = self.rep(x)
        y0 = self.head0(phi).squeeze(-1)
        y1 = self.head1(phi).squeeze(-1)
        return y0, y1, phi

def compute_rbf_mmd(phi_t: torch.Tensor, phi_c: torch.Tensor) -> torch.Tensor:
    if phi_t.size(0) < 2 or phi_c.size(0) < 2:
        return torch.tensor(0.0, device=phi_t.device)
    mean_t = phi_t.mean(dim=0)
    mean_c = phi_c.mean(dim=0)
    return torch.sum((mean_t - mean_c) ** 2)

def train_cfrnet(X_tr, T_tr, Y_tr, cfg: dict, device: str):
    model = CFRNet(
        in_dim=X_tr.shape[1],
        hidden_dim=cfg["tarnet"]["hidden_dim"],
        rep_dim=cfg["tarnet"]["rep_dim"],
    ).to(device)
    ds = TensorDataset(torch.tensor(X_tr), torch.tensor(T_tr), torch.tensor(Y_tr))
    loader = DataLoader(ds, batch_size=cfg["tarnet"]["batch_size"], shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["tarnet"]["lr"], weight_decay=1e-3)
    mmd_w = cfg["tarnet"]["mmd_weight"]

    model.train()
    for _ in range(cfg["tarnet"]["epochs"]):
        for xb, tb, yb in loader:
            xb, tb, yb = xb.to(device), tb.to(device), yb.to(device)
            opt.zero_grad()
            y0, y1, phi = model(xb)
            y_pred = tb * y1 + (1.0 - tb) * y0
            factual_loss = torch.mean((y_pred - yb) ** 2)
            mmd_loss = compute_rbf_mmd(phi[tb > 0.5], phi[tb <= 0.5])
            loss = factual_loss + mmd_w * mmd_loss
            loss.backward()
            opt.step()
    model.eval()
    return model

def compute_policy_metrics(cate_pred: np.ndarray, tau_true: np.ndarray, budget_frac: float = 0.30) -> dict:
    # 1) PEHE (Precision in Estimation of Heterogeneous Effect)
    pehe = float(np.sqrt(np.mean((cate_pred - tau_true) ** 2)))
    # 2) ATE Absolute Error
    ate_err = float(abs(np.mean(cate_pred) - np.mean(tau_true)))
    # 3) Normalized AUUC / Uplift Gain Curve (using ground-truth tau for exact counterfactual policy gain)
    order = np.argsort(-cate_pred)
    sorted_tau = tau_true[order]
    cum_gain = np.cumsum(sorted_tau)
    random_gain = np.linspace(0.0, np.sum(tau_true), len(tau_true))
    auuc = float(np.mean(cum_gain - random_gain))
    # 4) Policy Value at Top-k% Budget (mean true uplift of targeted group)
    k = max(1, int(round(budget_frac * len(tau_true))))
    top_k_uplift = float(np.mean(sorted_tau[:k]))
    sleeping_dog_rate = float(np.mean(sorted_tau[:k] < 0.0) * 100.0)
    return {
        "pehe": round(pehe, 4),
        "ate_err": round(ate_err, 4),
        "auuc": round(auuc, 2),
        "top30_uplift": round(top_k_uplift, 4),
        "sleeping_dog_pct": round(sleeping_dog_rate, 1),
    }

def bootstrap_pehe_ci(cate_pred: np.ndarray, tau_true: np.ndarray, n_boot: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    sq_err = (cate_pred - tau_true) ** 2
    idx = rng.integers(0, len(sq_err), size=(n_boot, len(sq_err)))
    pehes = np.sqrt(sq_err[idx].mean(axis=1))
    lo, hi = np.percentile(pehes, [2.5, 97.5])
    return f"[{lo:.3f}, {hi:.3f}]"

def main():
    with open("configs/causal_bench.yaml") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = generate_confounded_causal_dataset(
        n_samples=cfg["data"]["n_samples"],
        n_features=cfg["data"]["n_features"],
        confounding_strength=cfg["data"]["confounding_strength"],
        test_size=cfg["data"]["test_size"],
        seed=cfg["seed"],
    )
    X_tr, T_tr, Y_tr = data["X_train"], data["T_train"], data["Y_train"]
    X_te, T_te, Y_te, tau_te = data["X_test"], data["T_test"], data["Y_test"], data["tau_test"]
    budget_frac = cfg["policy"]["default_budget_fraction"]

    xgb_params = dict(n_estimators=120, max_depth=4, learning_rate=0.06, subsample=0.85, random_state=cfg["seed"], verbosity=0)

    results_rows = []
    preds_store = {}

    # 1) Predictive Baseline (Outcome-Only XGBoost ignoring Treatment)
    m_pred = XGBRegressor(**xgb_params).fit(X_tr, Y_tr)
    t0 = time.perf_counter()
    pred_score = m_pred.predict(X_te)
    lat_pred = (time.perf_counter() - t0) * 1000.0
    m = compute_policy_metrics(pred_score, tau_te, budget_frac)
    preds_store["Predictive Baseline (Outcome-Only)"] = pred_score.tolist()
    results_rows.append({"Estimator": "Predictive Baseline (Outcome-Only)", "PEHE (↓)": m["pehe"], "95% PEHE CI": bootstrap_pehe_ci(pred_score, tau_te), "ATE Error (↓)": m["ate_err"], "Qini / AUUC (↑)": m["auuc"], "Top-30% Uplift (↑)": m["top30_uplift"], "Sleeping Dogs (%) (↓)": m["sleeping_dog_pct"], "Infer_ms": round(lat_pred, 2)})

    # 2) S-Learner (XGBoost)
    XT_tr = np.column_stack([X_tr, T_tr])
    m_s = XGBRegressor(**xgb_params).fit(XT_tr, Y_tr)
    t0 = time.perf_counter()
    cate_s = m_s.predict(np.column_stack([X_te, np.ones(len(X_te))])) - m_s.predict(np.column_stack([X_te, np.zeros(len(X_te))]))
    lat_s = (time.perf_counter() - t0) * 1000.0
    m = compute_policy_metrics(cate_s, tau_te, budget_frac)
    preds_store["S-Learner (XGBoost)"] = cate_s.tolist()
    results_rows.append({"Estimator": "S-Learner (XGBoost)", "PEHE (↓)": m["pehe"], "95% PEHE CI": bootstrap_pehe_ci(cate_s, tau_te), "ATE Error (↓)": m["ate_err"], "Qini / AUUC (↑)": m["auuc"], "Top-30% Uplift (↑)": m["top30_uplift"], "Sleeping Dogs (%) (↓)": m["sleeping_dog_pct"], "Infer_ms": round(lat_s, 2)})

    # 3) T-Learner (XGBoost)
    m_t0 = XGBRegressor(**xgb_params).fit(X_tr[T_tr == 0], Y_tr[T_tr == 0])
    m_t1 = XGBRegressor(**xgb_params).fit(X_tr[T_tr == 1], Y_tr[T_tr == 1])
    t0 = time.perf_counter()
    cate_t = m_t1.predict(X_te) - m_t0.predict(X_te)
    lat_t = (time.perf_counter() - t0) * 1000.0
    m = compute_policy_metrics(cate_t, tau_te, budget_frac)
    preds_store["T-Learner (XGBoost)"] = cate_t.tolist()
    results_rows.append({"Estimator": "T-Learner (XGBoost)", "PEHE (↓)": m["pehe"], "95% PEHE CI": bootstrap_pehe_ci(cate_t, tau_te), "ATE Error (↓)": m["ate_err"], "Qini / AUUC (↑)": m["auuc"], "Top-30% Uplift (↑)": m["top30_uplift"], "Sleeping Dogs (%) (↓)": m["sleeping_dog_pct"], "Infer_ms": round(lat_t, 2)})

    # 4) Doubly Robust Learner (DR-Learner / AIPW)
    prop_clf = LogisticRegression(max_iter=500).fit(X_tr, T_tr.astype(int))
    e_hat = np.clip(prop_clf.predict_proba(X_tr)[:, 1], 0.05, 0.95)
    mu0_hat = m_t0.predict(X_tr)
    mu1_hat = m_t1.predict(X_tr)
    pseudo_y = (mu1_hat - mu0_hat) + T_tr * (Y_tr - mu1_hat) / e_hat - (1.0 - T_tr) * (Y_tr - mu0_hat) / (1.0 - e_hat)
    m_dr = XGBRegressor(**xgb_params).fit(X_tr, pseudo_y)
    t0 = time.perf_counter()
    cate_dr = m_dr.predict(X_te)
    lat_dr = (time.perf_counter() - t0) * 1000.0
    m = compute_policy_metrics(cate_dr, tau_te, budget_frac)
    preds_store["DR-Learner (AIPW + XGBoost)"] = cate_dr.tolist()
    results_rows.append({"Estimator": "DR-Learner (AIPW + XGBoost)", "PEHE (↓)": m["pehe"], "95% PEHE CI": bootstrap_pehe_ci(cate_dr, tau_te), "ATE Error (↓)": m["ate_err"], "Qini / AUUC (↑)": m["auuc"], "Top-30% Uplift (↑)": m["top30_uplift"], "Sleeping Dogs (%) (↓)": m["sleeping_dog_pct"], "Infer_ms": round(lat_dr, 2)})

    # 5) Neural CFRNet / TARNet + MMD Balancing (PyTorch)
    cfr = train_cfrnet(X_tr, T_tr, Y_tr, cfg, device)
    t0 = time.perf_counter()
    with torch.no_grad():
        y0_te, y1_te, _ = cfr(torch.tensor(X_te, device=device))
        cate_cfr = (y1_te - y0_te).cpu().numpy()
    lat_cfr = (time.perf_counter() - t0) * 1000.0
    m = compute_policy_metrics(cate_cfr, tau_te, budget_frac)
    preds_store["Neural CFRNet (TARNet + MMD)"] = cate_cfr.tolist()
    results_rows.append({"Estimator": "Neural CFRNet (TARNet + MMD)", "PEHE (↓)": m["pehe"], "95% PEHE CI": bootstrap_pehe_ci(cate_cfr, tau_te), "ATE Error (↓)": m["ate_err"], "Qini / AUUC (↑)": m["auuc"], "Top-30% Uplift (↑)": m["top30_uplift"], "Sleeping Dogs (%) (↓)": m["sleeping_dog_pct"], "Infer_ms": round(lat_cfr, 2)})

    # Save CFRNet checkpoint & scaler for FastAPI serving
    torch.save({
        "state_dict": cfr.state_dict(),
        "in_dim": X_tr.shape[1],
        "hidden_dim": cfg["tarnet"]["hidden_dim"],
        "rep_dim": cfg["tarnet"]["rep_dim"],
        "scaler_mean": data["scaler_mean"],
        "scaler_scale": data["scaler_scale"],
    }, "checkpoints/cfrnet_causal_model.pt")

    # --- Causal Refutation Suite on CFRNet ---
    rng = np.random.default_rng(cfg["seed"] + 1)
    true_ate = float(np.mean(tau_te))
    est_ate = float(np.mean(cate_cfr))

    # Refutation 1: Placebo Treatment (permute T randomly -> estimated ATE should collapse near 0)
    T_placebo = rng.permutation(T_tr)
    cfr_placebo = train_cfrnet(X_tr, T_placebo, Y_tr, cfg, device)
    with torch.no_grad():
        py0, py1, _ = cfr_placebo(torch.tensor(X_te, device=device))
        placebo_ate = float((py1 - py0).mean().cpu().item())

    # Refutation 2: Random Common Cause (add synthetic noise confounder -> ATE should remain stable)
    X_tr_rcc = np.column_stack([X_tr, rng.normal(0, 1, size=(len(X_tr), 1)).astype(np.float32)])
    X_te_rcc = np.column_stack([X_te, rng.normal(0, 1, size=(len(X_te), 1)).astype(np.float32)])
    cfr_rcc = train_cfrnet(X_tr_rcc, T_tr, Y_tr, cfg, device)
    with torch.no_grad():
        ry0, ry1, _ = cfr_rcc(torch.tensor(X_te_rcc, device=device))
        rcc_ate = float((ry1 - ry0).mean().cpu().item())

    refutation_rows = [
        {"Refutation_Test": "Original CFRNet Estimate", "Estimated_ATE": round(est_ate, 4), "Reference_Value": round(true_ate, 4), "Status": "PASS (Baseline)"},
        {"Refutation_Test": "Placebo Treatment (Permuted T)", "Estimated_ATE": round(placebo_ate, 4), "Reference_Value": 0.0, "Status": "PASS" if abs(placebo_ate) < 0.15 else "WARN"},
        {"Refutation_Test": "Random Common Cause (+Noise)", "Estimated_ATE": round(rcc_ate, 4), "Reference_Value": round(est_ate, 4), "Status": "PASS" if abs(rcc_ate - est_ate) < 0.10 else "WARN"},
    ]

    with open("results/phase1_causal_benchmark.json", "w") as f:
        json.dump({
            "true_ate": round(true_ate, 4),
            "benchmark_rows": results_rows,
            "refutation_rows": refutation_rows,
            "tau_test": tau_te.tolist(),
            "preds": preds_store,
        }, f, indent=2)

    print("\n=== Table 1: CATE Estimation & Uplift Policy Benchmark (N_test=1000, Confounded DGP) ===")
    print(pd.DataFrame(results_rows).to_markdown(index=False))

    print("\n=== Table 2: Automated Causal Refutation Suite (CFRNet) ===")
    print(pd.DataFrame(refutation_rows).to_markdown(index=False))

if __name__ == "__main__":
    main()
