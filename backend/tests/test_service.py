import io
import pathlib
import sys
import types

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from service import main  # noqa: E402


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (180, 120, 100)).save(buf, "PNG")
    return buf.getvalue()


def _fake(run, grun, image, thr, gthr):
    return {"id": "abc", "status": "answer", "model": run.run_id, "calibrated": True,
            "threshold": thr, "predicted": "nv", "confidence": 0.9,
            "triage": {"benign": 0.9, "indeterminate": 0.05, "malignant": 0.05},
            "probabilities": {"nv": 0.9}, "cropUrl": "data:x", "heatUrl": "data:y", "inferenceMs": 3}


def setup_function(_):
    main.state.run = types.SimpleNamespace(run_id="r", threshold=0.7)
    main.state.grun = None
    main.state.requests = main.state.errors = 0
    main.state.by_status = {}
    main.state.ms_total = 0.0


def test_health_and_no_model():
    c = TestClient(main.app)
    assert c.get("/health").json() == {"status": "ok", "model": "r", "calibrated": True}
    main.state.run = None
    assert c.get("/health").json()["status"] == "no_model"
    assert c.post("/predict", files={"file": ("a.png", _png(), "image/png")}).status_code == 503


def test_predict_explain_metrics(monkeypatch):
    monkeypatch.setattr(main, "predict_json", _fake)
    c = TestClient(main.app)
    r = c.post("/predict", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 200 and r.json()["predicted"] == "nv" and r.json()["threshold"] == 0.7
    assert "disclaimer" in r.json()
    e = c.post("/explain", files={"file": ("a.png", _png(), "image/png")}).json()
    assert e["heatUrl"] == "data:y"
    m = c.get("/metrics").json()
    assert m["requests"] == 2 and m["by_status"] == {"answer": 2}


def test_bad_upload():
    c = TestClient(main.app)
    assert c.post("/predict", files={"file": ("a.txt", b"nope", "text/plain")}).status_code == 400


def test_oversize_upload_refused(monkeypatch):
    monkeypatch.setattr(main, "predict_json", _fake)
    monkeypatch.setattr(main, "MAX_BYTES", 1000)
    c = TestClient(main.app)
    r = c.post("/predict", files={"file": ("a.bin", b"x" * 5000, "image/png")})
    assert r.status_code == 413


def test_pixel_limit_refused(monkeypatch):
    monkeypatch.setattr(main, "predict_json", _fake)
    monkeypatch.setattr(main, "MAX_PIXELS", 100)
    c = TestClient(main.app)
    r = c.post("/predict", files={"file": ("a.png", _png(), "image/png")})
    assert r.status_code == 413
