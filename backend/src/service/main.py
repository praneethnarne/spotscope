"""HTTP service around the demo inference path.

    RUN_DIR=results/runs/pad_ft_effb0_phoneaug uvicorn service.main:app --app-dir backend/src

Endpoints: GET /health, POST /predict (image upload), POST /explain (same image,
returns only the model's 224x224 view and the Grad-CAM layer), GET /metrics.
Research prototype only: responses are not medical advice.
"""

from __future__ import annotations

import io
import os
import pathlib
import sys
import time
from typing import Optional

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from PIL import Image, UnidentifiedImageError  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from demo.api import predict_json  # noqa: E402

UNCALIBRATED_THRESHOLD = 0.5
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 50_000_000  # reject decompression bombs before decoding
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
DISCLAIMER = "Research prototype. Not a diagnosis; see a clinician."


class Health(BaseModel):
    status: str
    model: Optional[str]
    calibrated: bool


class Prediction(BaseModel):
    id: str
    status: str  # answer | unsure | unfamiliar
    model: str
    calibrated: bool
    threshold: float
    predicted: Optional[str] = None
    confidence: Optional[float] = None
    triage: Optional[dict[str, float]] = None
    probabilities: Optional[dict[str, float]] = None
    inferenceMs: int
    disclaimer: str = DISCLAIMER


class Explanation(BaseModel):
    id: str
    cropUrl: str
    heatUrl: str


class Metrics(BaseModel):
    requests: int
    errors: int
    by_status: dict[str, int]
    mean_inference_ms: Optional[float]


class _State:
    run = None
    grun = None
    requests = 0
    errors = 0
    by_status: dict[str, int] = {}
    ms_total = 0.0


state = _State()
app = FastAPI(title="SpotScope", version="0.1")


def load_models(run_dir: Optional[str] = None) -> None:
    from demo.inference import load_run
    run_dir = run_dir or os.environ.get("RUN_DIR")
    if not run_dir:
        raise RuntimeError("set RUN_DIR to a results/runs/<run> folder")
    state.run = load_run(run_dir)
    gdir = os.environ.get("GROUP_RUN_DIR")
    state.grun = load_run(gdir) if gdir else None


@app.on_event("startup")
def _startup() -> None:
    if state.run is None and os.environ.get("RUN_DIR"):
        load_models()


def _threshold() -> float:
    thr = getattr(state.run, "threshold", None)
    return thr if thr is not None else UNCALIBRATED_THRESHOLD


async def _read_limited(file: UploadFile) -> bytes:
    """Read at most MAX_BYTES + 1, so an oversized upload is refused without being held in memory."""
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image over 10 MB")
    return data


def _infer(data: bytes) -> dict:
    if state.run is None:
        raise HTTPException(503, "model not loaded")
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image over 10 MB")
    try:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(413, "image too large in pixels")
        image.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(400, "not a readable image")
    started = time.perf_counter()
    try:
        out = predict_json(state.run, state.grun, image, _threshold(),
                           getattr(state.grun, "threshold", None) or UNCALIBRATED_THRESHOLD)
    except Exception:
        state.errors += 1
        raise HTTPException(500, "inference failed")
    state.requests += 1
    state.by_status[out["status"]] = state.by_status.get(out["status"], 0) + 1
    state.ms_total += (time.perf_counter() - started) * 1000
    return out


@app.get("/health", response_model=Health)
def health() -> Health:
    run = state.run
    return Health(status="ok" if run is not None else "no_model",
                  model=getattr(run, "run_id", None), calibrated=getattr(run, "threshold", None) is not None)


@app.post("/predict", response_model=Prediction)
async def predict(file: UploadFile = File(...)) -> Prediction:
    out = _infer(await _read_limited(file))
    return Prediction(**{k: out.get(k) for k in Prediction.model_fields if k in out})


@app.post("/explain", response_model=Explanation)
async def explain(file: UploadFile = File(...)) -> Explanation:
    out = _infer(await _read_limited(file))
    return Explanation(id=out["id"], cropUrl=out["cropUrl"], heatUrl=out["heatUrl"])


@app.get("/metrics", response_model=Metrics)
def metrics() -> Metrics:
    n = state.requests
    return Metrics(requests=n, errors=state.errors, by_status=dict(state.by_status),
                   mean_inference_ms=round(state.ms_total / n, 1) if n else None)
