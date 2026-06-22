"""
Sklearn Model Server
Loads any sklearn model from MLflow and serves it via FastAPI.
"""

import os
import mlflow.sklearn
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import time

app = FastAPI(title="Sklearn Model Server")

# globals
model = None
model_name = os.getenv("MODEL_NAME", "unknown")
model_version = os.getenv("MODEL_VERSION", "1")
load_time = None

class PredictRequest(BaseModel):
    inputs: List[List[float]]

class PredictResponse(BaseModel):
    predictions: List[int]
    model_name: str
    model_version: str
    latency_ms: float


@app.on_event("startup")
async def load_model():
    global model, load_time
    model_uri = os.getenv("MODEL_URI")
    print(f"Loading model from: {model_uri}")
    model = mlflow.sklearn.load_model(model_uri)
    load_time = time.time()
    print("Model loaded successfully")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return {"status": "ready", "model": model_name}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start = time.time()
    inputs = np.array(request.inputs)
    predictions = model.predict(inputs).tolist()
    latency = (time.time() - start) * 1000

    return PredictResponse(
        predictions=predictions,
        model_name=model_name,
        model_version=model_version,
        latency_ms=round(latency, 3)
    )
