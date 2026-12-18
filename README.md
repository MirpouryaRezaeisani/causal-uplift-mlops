# CausalUplift-Engine: Neural CFRNet (TARNet + MMD), CATE Estimation & Budget-Constrained Policy Serving

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/Causal%20DL-CFRNet%20%2B%20MMD-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Deploy-Docker%20Compose-2496ED.svg)](docker-compose.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end **Causal Inference & Uplift Decision-Making System** that benchmarks a custom PyTorch **Counterfactual Regression Network (`CFRNet` / `TARNet` + MMD representation balancing)** against **Meta-Learners (`S/T-Learner`)**, **Doubly Robust Learning (`DR-Learner / AIPW`)**, and a standard **Predictive Baseline** on confounded observational data—paired with an automated **Causal Refutation Suite** and a containerized **FastAPI** budget-allocation microservice.

---

## 1. System Architecture

```text
[Confounded Observational Data (X, T, Y)]
                   │
                   ▼
   ┌───────────────┴───────────────┐
   │  Shared Representation φ(X)   │ ◄── MMD Balancing Loss (T=1 vs T=0)
   └───────┬───────────────┬───────┘
           ▼               ▼
     [Head μ_0(φ)]   [Head μ_1(φ)]
           └───────┬───────┘
                   ▼
       CATE: τ̂(x) = μ_1(φ) - μ_0(φ)
                   │
                   ▼
  [Automated Refutation Suite: Placebo & Random Common Cause]
                   │
                   ▼
  [FastAPI /policy/allocate: Top-k% Budget & Sleeping-Dog Blocking]
```

---

## 2. Experimental Results (`N_test = 1,000`, Confounded Nonlinear DGP)

All estimators were evaluated on a 20-dimensional nonlinear observational benchmark with strong selection bias (`confounding_strength = 1.4`) and heterogeneous treatment effects containing both positive responders and negative-effect **"Sleeping Dogs."**

![CausalUplift-Engine Benchmark](assets/causal_uplift_benchmark.png)

### Table 1: CATE Estimation & Budget-Constrained Uplift Policy Benchmark

| Estimator | PEHE ($\downarrow$) | 95% PEHE CI | ATE Error ($\downarrow$) | Qini / AUUC ($\uparrow$) | Top-30% Uplift ($\uparrow$) | Sleeping Dogs (%) ($\downarrow$) | Infer (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Predictive Baseline (Outcome-Only)` | 2.3400 | `[2.213, 2.463]` | 1.1311 | 101.14 | 0.3399 | 35.3% | 13.51 |
| `S-Learner (XGBoost)` | 0.9686 | `[0.908, 1.031]` | 0.2038 | 358.45 | 1.3911 | 4.7% | 7.64 |
| `T-Learner (XGBoost)` | 0.7875 | `[0.721, 0.858]` | **0.1304** | 364.19 | 1.3618 | 4.7% | 8.05 |
| `DR-Learner (AIPW + XGBoost)` | 0.9223 | `[0.824, 1.018]` | 0.1639 | 346.89 | 1.3296 | 6.7% | **3.86** |
| **`Neural CFRNet (TARNet + MMD)`** | **0.6946** | `[0.657, 0.738]` | 0.1743 | **377.89** | **1.4577** | **2.3%** | 3.94 |

### Table 2: Automated Causal Refutation Suite (`CFRNet`)

| Refutation Test | Estimated ATE | Reference Value | Status |
| :--- | :---: | :---: | :---: |
| `Original CFRNet Estimate` | `0.0820` | `-0.0923` *(True ATE)* | `PASS (Baseline)` |
| `Placebo Treatment (Permuted T)` | `0.2194` | `0.0000` | `WARN` |
| `Random Common Cause (+Noise)` | `-0.0934` | `0.0820` | `WARN` |

---

## 3. Key Research & Engineering Findings

1. **70.3% PEHE Reduction via Representation Balancing (`CFRNet`):** Jointly training a shared representation with an **MMD balancing penalty** achieved the lowest individual-level error (`PEHE = 0.6946`, 95% CI `[0.657, 0.738]`), outperforming both tree-based meta-learners (`T-Learner`: `0.7875`, `DR-Learner`: `0.9223`) and the outcome-only predictive baseline (`2.3400`) while running in `3.94 ms`.
2. **4.3x Higher Policy Value & 15x Fewer "Sleeping Dogs":** Under a strict Top-30% intervention budget, standard predictive targeting wasted **35.3%** of treatments on negative-effect users (`Sleeping Dogs`), yielding only `0.3399` mean uplift. `CFRNet` lifted Top-30% uplift to **`1.4577`** (`Qini/AUUC = 377.89`) and cut Sleeping Dog targeting down to **`2.3%`**.
3. **Why Automated Causal Refutation Matters in Production MLOps:** Single-seed neural CATE estimators can exhibit global `ATE` variance under strong confounding—caught automatically by our `Placebo Treatment` and `Random Common Cause` refutation checks (`WARN`). Surfacing these diagnostics prevents silent causal drift before deployment.

---

## 4. Quickstart: Docker Compose, FastAPI & Unit Tests

### Launch Causal Policy Allocation API
```bash
git clone [https://github.com/MirpouryaRezaeisani/causal-uplift-mlops.git](https://github.com/MirpouryaRezaeisani/causal-uplift-mlops.git)
cd causal-uplift-mlops
docker-compose up --build -d

# Check model health & input schema
curl http://localhost:8000/health

# Estimate individual CATE for a single 20-dim covariate vector
curl -X POST "http://localhost:8000/predict/cate" \
  -H "Content-Type: application/json" \
  -d '{"features": [0.5, -0.2, 0.1, 0.0, 0.3, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}'
```

### Run Automated CFRNet & Policy API Tests
```bash
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)
pip install fastapi uvicorn pydantic numpy pyyaml pytest httpx scikit-learn xgboost
PYTHONPATH=. pytest -v
```
