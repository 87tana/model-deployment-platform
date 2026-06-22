"""
ONNX Model Server
Loads any ONNX model from MLflow and serves it via FastAPI.
"""

import os
import mlflow.onnx
import onnxruntime as rt
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import time

app = FastAPI(title="ONNX Model Server")

# globals
session = None
model_name = os.getenv("MODEL_NAME", "unknown")
model_version = os.getenv("MODEL_VERSION", "1")
input_name = None

class PredictRequest(BaseModel):
    inputs: List[List[float]]

class PredictResponse(BaseModel):
    predictions: List[int]
    model_name: str
    model_version: str
    latency_ms: float


@app.on_event("startup")
async def load_model():
    global session, input_name
    model_uri = os.getenv("MODEL_URI")
    print(f"Loading ONNX model from: {model_uri}")

    # load onnx model via mlflow then create runtime session
    onnx_model = mlflow.onnx.load_model(model_uri)

    import onnx
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".onnx", delete=False) as f:
        import onnx
        onnx.save(onnx_model, f.name)
        session = rt.InferenceSession(f.name)

    input_name = session.get_inputs()[0].name
    print(f"ONNX model loaded. Input name: {input_name}")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    if session is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return {"status": "ready", "model": model_name}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if session is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    start = time.time()
    inputs = np.array(request.inputs, dtype=np.float32)
    outputs = session.run(None, {input_name: inputs})
    predictions = outputs[0].argmax(axis=1).tolist()
    latency = (time.time() - start) * 1000

    return PredictResponse(
        predictions=predictions,
        model_name=model_name,
        model_version=model_version,
        latency_ms=round(latency, 3)
    )
