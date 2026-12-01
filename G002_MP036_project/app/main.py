"""Minimal JSON-logged FastAPI prediction service."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Literal
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"
INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"
logger = logging.getLogger("mp036.predictions")
logger.setLevel(logging.INFO)
if not logger.handlers:
    logger.addHandler(logging.StreamHandler())
_model = None


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    distance_km: float = Field(..., gt=0, le=35)
    tiffins: float = Field(..., ge=2.5)
    handovers: int = Field(..., ge=0)
    wait_at_station_min: float = Field(..., ge=0)
    rider_age: float = Field(..., ge=12, le=100)
    temp_c: float
    transport: Literal["bicycle", "local_train", "scooter"]
    route_zone: Literal["Central", "Suburb", "Old City"]


app = FastAPI(title="MP036 Tiffin Delivery API", version="1.0")


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError("Model is missing. Run `python -m src.mp036.pipeline` first.")
        _model = joblib.load(MODEL_PATH)
    return _model


@app.get("/", include_in_schema=False)
def home() -> FileResponse:
    """Demo web page for the prediction service (opens at the base URL)."""
    return FileResponse(INDEX_PATH, media_type="text/html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict[str, float]:
    values = request.model_dump()
    frame = pd.DataFrame([values])
    prediction = float(get_model().predict(frame)[0])
    logger.info(json.dumps({"event": "prediction", "prediction_minutes": round(prediction, 3)}))
    return {"prediction": prediction}
