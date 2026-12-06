"""FastAPI-приложение: загружает model.pkl из volume и отдаёт предсказания."""
import os
import pickle
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "/app/models/model.pkl"))

app = FastAPI(title="Airbnb Price Predictor", version="1.0.0")

model = None


@app.on_event("startup")
def load_model():
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Модель не найдена: {MODEL_PATH}")
    with MODEL_PATH.open("rb") as f:
        model = pickle.load(f)
    print(f"Модель загружена: {MODEL_PATH}")


class ListingFeatures(BaseModel):
    latitude: float = Field(..., example=51.5111)
    longitude: float = Field(..., example=-0.19825)
    accommodates: int = Field(..., example=2)
    bathrooms: Optional[float] = Field(None, example=1.0)
    bedrooms: Optional[float] = Field(None, example=1.0)
    beds: Optional[float] = Field(None, example=1.0)
    minimum_nights: float = Field(..., example=4.0)
    neighbourhood_cleansed: str = Field(..., example="Kensington and Chelsea")
    property_type: str = Field(..., example="Entire rental unit")
    room_type: str = Field(..., example="Entire home/apt")


class PredictionResponse(BaseModel):
    predicted_price: float


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: ListingFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Модель не загружена")
    row = pd.DataFrame([features.model_dump()])
    try:
        pred = model.predict(row)[0]
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Ошибка предсказания: {e}")

    return PredictionResponse(predicted_price=float(pred))