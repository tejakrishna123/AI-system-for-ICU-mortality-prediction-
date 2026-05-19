import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from uuid import uuid4

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent / "part1_model_development" / "models"
MODEL_PATH = MODEL_DIR / "trained_model.pkl"
META_PATH = MODEL_DIR / "model_metadata.json"


class Demographics(BaseModel):
    gender: Optional[str] = None
    age: Optional[str] = None
    unit_type: Optional[str] = None


class PredictRequest(BaseModel):
    patient_id: Optional[str] = None
    diagnosis_text: str = Field(..., min_length=1)
    admission_text: Optional[str] = None
    history_text: Optional[str] = None
    demographics: Optional[Demographics] = None


class PredictResponse(BaseModel):
    patient_id: str
    prediction: str
    probability: dict
    model_version: str
    timestamp: str


app = FastAPI(title="ICU Mortality Prediction API", version="1.0.0")


def _normalize_age(age_value: Optional[str]) -> str:
    if not age_value:
        return "unknown"
    s = str(age_value).strip()
    if s.startswith(">"):
        return "90_plus"
    if s.isdigit():
        bucket = (int(s) // 10) * 10
        return f"{bucket}s"
    return s.lower().replace(" ", "_")


def _build_text(payload: PredictRequest) -> str:
    parts = [payload.diagnosis_text]
    if payload.admission_text:
        parts.append(payload.admission_text)
    if payload.history_text:
        parts.append(payload.history_text)

    if payload.demographics:
        parts.append(f"gender_{(payload.demographics.gender or 'unknown').lower()}")
        parts.append(f"age_{_normalize_age(payload.demographics.age)}")
        parts.append(f"unit_{(payload.demographics.unit_type or 'unknown').lower().replace(' ', '_')}")

    return " ".join(parts).strip()


def _load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {MODEL_PATH}. "
            "Run part1_model_development/model_development.py first."
        )
    return joblib.load(MODEL_PATH)


def _load_metadata() -> dict:
    if META_PATH.exists():
        with open(META_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"model_version": "unknown"}


model = None
metadata = None


@app.on_event("startup")
def startup_event() -> None:
    global model, metadata
    model = _load_model()
    metadata = _load_metadata()


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    feature_text = _build_text(payload)
    if not feature_text:
        raise HTTPException(status_code=400, detail="No usable input text provided.")

    proba_expired = float(model.predict_proba([feature_text])[0][1])
    proba_alive = 1.0 - proba_expired
    pred = "Expired" if proba_expired >= 0.5 else "Alive"

    return PredictResponse(
        patient_id=payload.patient_id or str(uuid4()),
        prediction=pred,
        probability={"alive": round(proba_alive, 6), "expired": round(proba_expired, 6)},
        model_version=metadata.get("model_version", "unknown"),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
