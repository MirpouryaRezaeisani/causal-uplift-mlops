import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from app.policy_service import CausalPolicyEngine

class SingleCateRequest(BaseModel):
    features: list[float] = Field(..., min_length=20, max_length=20, description="20-dimensional covariate vector")

class PolicyAllocationRequest(BaseModel):
    candidates: list[list[float]] = Field(..., min_length=1, description="Batch of 20-dim candidate covariate vectors")
    budget_fraction: float = Field(default=0.30, gt=0.0, le=1.0)
    min_uplift_threshold: float = Field(default=0.0, description="Minimum CATE required to treat (blocks sleeping dogs)")

engine: CausalPolicyEngine | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    ckpt_path = os.getenv("CAUSAL_CKPT_PATH", "checkpoints/cfrnet_causal_model.pt")
    engine = CausalPolicyEngine(checkpoint_path=ckpt_path)
    yield

app = FastAPI(
    title="CausalUplift-Engine Policy API",
    description="Neural CFRNet (TARNet + MMD) CATE Estimation & Budget-Constrained Uplift Policy Allocation",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": "CFRNet (TARNet + MMD)",
        "input_dim": engine.in_dim if engine else None,
        "device": engine.device if engine else None,
    }

@app.post("/predict/cate")
def predict_single_cate(req: SingleCateRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="CausalPolicyEngine not initialized")
    try:
        return engine.predict_cate(req.features)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

@app.post("/policy/allocate")
def allocate_policy(req: PolicyAllocationRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="CausalPolicyEngine not initialized")
    try:
        return engine.allocate_budget(
            candidates=req.candidates,
            budget_fraction=req.budget_fraction,
            min_uplift_threshold=req.min_uplift_threshold,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
