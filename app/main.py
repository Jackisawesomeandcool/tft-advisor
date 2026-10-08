"""FastAPI service exposing the advisor, plus the single-page UI."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from tft_advisor.advisor import Advisor
from tft_advisor.model import Bundle

MODEL_PATH = Path(os.environ.get("TFT_MODEL_PATH", "models/advisor.joblib"))
STATIC = Path(__file__).parent / "static"

app = FastAPI(title="TFT Advisor", version="0.1.0")
_advisor: Advisor | None = None


def get_advisor() -> Advisor:
    global _advisor
    if _advisor is None:
        if not MODEL_PATH.exists():
            raise HTTPException(503, f"Model not found at {MODEL_PATH}. Run the train command first.")
        _advisor = Advisor(Bundle.load(MODEL_PATH))
    return _advisor


class AugmentRequest(BaseModel):
    held_augments: list[str] = Field(default_factory=list, max_length=3)
    items: list[str] = Field(default_factory=list, max_length=40)
    offered: list[str] = Field(min_length=1, max_length=5)
    comp: str | None = None


class BuildRequest(BaseModel):
    augments: list[str] = Field(default_factory=list, max_length=3)
    items: list[str] = Field(default_factory=list, max_length=40)
    top_n: int = Field(3, ge=1, le=10)


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.get("/api/catalog")
def catalog():
    v = get_advisor().bundle.vocab
    return {"augments": v.augments, "items": v.items, "comps": v.comps}


@app.get("/api/metrics")
def metrics():
    return get_advisor().bundle.metrics


@app.post("/api/augments/rank")
def rank_augments(req: AugmentRequest):
    try:
        return {"results": get_advisor().rank_augments(req.held_augments, req.items, req.offered, req.comp)}
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/api/builds")
def builds(req: BuildRequest):
    try:
        return {"results": get_advisor().recommend_builds(req.augments, req.items, req.top_n)}
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
