"""ONNX-only inference API: PyTorch is not required by the serving container."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Digits CNN inference", version="0.1.0")


class PredictRequest(BaseModel):
    images: list[list[list[float]]] = Field(min_length=1, max_length=256)


class PredictResponse(BaseModel):
    classes: list[int]
    confidence: list[float]


def _expected_api_key() -> str:
    secret_file = os.getenv("API_KEY_FILE")
    if secret_file:
        return Path(secret_file).read_text(encoding="utf-8").strip()
    return os.getenv("API_KEY", "")


@lru_cache(maxsize=1)
def get_session():
    import onnxruntime as ort

    model_path = os.getenv("MODEL_PATH", "artifacts/digits_cnn.onnx")
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")
    return ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])


@app.get("/health")
def health() -> dict[str, str]:
    try:
        get_session()
    except (FileNotFoundError, ImportError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest, x_api_key: str | None = Header(default=None)):
    expected_key = _expected_api_key()
    if expected_key and x_api_key != expected_key:
        raise HTTPException(status_code=401, detail="Invalid API key")
    try:
        images = np.asarray(payload.images, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Images must contain numbers") from exc
    if images.ndim != 3 or images.shape[1:] != (8, 8):
        raise HTTPException(status_code=422, detail="Expected [batch, 8, 8] images")
    if not np.isfinite(images).all() or np.any(images < 0) or np.any(images > 16):
        raise HTTPException(status_code=422, detail="Pixel values must be in [0, 16]")
    try:
        session = get_session()
    except (FileNotFoundError, ImportError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    logits = session.run(None, {"images": (images / 16.0)[:, None, :, :]})[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    probabilities = np.exp(logits)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    return PredictResponse(
        classes=probabilities.argmax(axis=1).astype(int).tolist(),
        confidence=probabilities.max(axis=1).astype(float).tolist(),
    )
