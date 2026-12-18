import os
import time
import numpy as np
import torch
from src.train_and_eval_cate import CFRNet

class CausalPolicyEngine:
    """Serves trained CFRNet (TARNet + MMD) for CATE estimation and budget-constrained policy allocation."""
    def __init__(self, checkpoint_path: str = "checkpoints/cfrnet_causal_model.pt"):
        self.checkpoint_path = checkpoint_path
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        if os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            self.in_dim = int(ckpt["in_dim"])
            self.model = CFRNet(
                in_dim=self.in_dim,
                hidden_dim=int(ckpt["hidden_dim"]),
                rep_dim=int(ckpt["rep_dim"]),
            ).to(self.device)
            self.model.load_state_dict(ckpt["state_dict"])
            self.scaler_mean = np.array(ckpt["scaler_mean"], dtype=np.float32)
            self.scaler_scale = np.array(ckpt["scaler_scale"], dtype=np.float32)
        else:
            self.in_dim = 20
            self.model = CFRNet(in_dim=self.in_dim).to(self.device)
            self.scaler_mean = np.zeros(self.in_dim, dtype=np.float32)
            self.scaler_scale = np.ones(self.in_dim, dtype=np.float32)

        self.model.eval()

    def _preprocess(self, features_list: list[list[float]]) -> torch.Tensor:
        arr = np.asarray(features_list, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.in_dim:
            raise ValueError(f"Expected feature matrix of shape [N, {self.in_dim}], got {arr.shape}")
        normed = (arr - self.scaler_mean) / np.where(self.scaler_scale == 0, 1.0, self.scaler_scale)
        return torch.tensor(normed, dtype=torch.float32, device=self.device)

    def predict_cate(self, features: list[float]) -> dict:
        t0 = time.perf_counter()
        x = self._preprocess([features])
        with torch.no_grad():
            y0, y1, _ = self.model(x)
            y0_val = float(y0[0].cpu().item())
            y1_val = float(y1[0].cpu().item())
            cate = y1_val - y0_val
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "y0_control": round(y0_val, 4),
            "y1_treated": round(y1_val, 4),
            "cate_uplift": round(cate, 4),
            "recommended_action": "TREAT" if cate > 0.0 else "DO_NOT_TREAT",
            "latency_ms": lat_ms,
        }

    def allocate_budget(
        self,
        candidates: list[list[float]],
        budget_fraction: float = 0.30,
        min_uplift_threshold: float = 0.0,
    ) -> dict:
        t0 = time.perf_counter()
        x = self._preprocess(candidates)
        with torch.no_grad():
            y0, y1, _ = self.model(x)
            cates = (y1 - y0).cpu().numpy()

        n = len(cates)
        max_treat = max(1, int(round(budget_fraction * n)))
        order = np.argsort(-cates)

        selected_indices = []
        for idx in order:
            if len(selected_indices) >= max_treat:
                break
            if float(cates[idx]) > min_uplift_threshold:
                selected_indices.append(int(idx))

        selected_set = set(selected_indices)
        decisions = [
            {
                "candidate_id": i,
                "cate_uplift": round(float(cates[i]), 4),
                "action": "TREAT" if i in selected_set else "DO_NOT_TREAT",
            }
            for i in range(n)
        ]

        expected_gain = round(float(sum(cates[i] for i in selected_indices)), 4)
        sleeping_dogs_blocked = int(np.sum(cates <= min_uplift_threshold))
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "total_candidates": n,
            "treated_count": len(selected_indices),
            "budget_fraction": budget_fraction,
            "sleeping_dogs_blocked": sleeping_dogs_blocked,
            "expected_total_uplift": expected_gain,
            "decisions": decisions,
            "latency_ms": lat_ms,
        }
