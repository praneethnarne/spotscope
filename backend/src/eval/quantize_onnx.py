"""INT8 dynamic quantisation of an exported ONNX model, checked on the full PAD-UFES-20 test split.

    python backend/src/eval/quantize_onnx.py --onnx C:/.../model.onnx --run pad_ft_effb0_phoneaug

Reports file size, ONNX Runtime CPU latency (batch 1, 10 warm-up, 50 timed) and triage
accuracy / macro F1 / malignant recall for FP32 ONNX and INT8, plus how often the triage
argmax agrees. The test split is scored once per variant and both are reported.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import tempfile
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401,E402

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from data import labels  # noqa: E402
from data.dataset import ISICDataset  # noqa: E402
from eval.evaluate import collapse_logits_to_triage  # noqa: E402
from train import metrics  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]


def run_all(sess, loader):
    name = sess.get_inputs()[0].name
    outs, ys = [], []
    for x, y in loader:
        outs.append(sess.run(None, {name: x.numpy()})[0])
        ys.append(y.numpy())
    return np.concatenate(outs), np.concatenate(ys)


def latency(sess, x):
    name = sess.get_inputs()[0].name
    for _ in range(10):
        sess.run(None, {name: x})
    t = []
    for _ in range(50):
        s = time.perf_counter()
        sess.run(None, {name: x})
        t.append((time.perf_counter() - s) * 1000)
    return round(statistics.median(t), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--run", default="pad_ft_effb0_phoneaug")
    a = ap.parse_args()
    cfg = json.loads((ROOT / "results" / "runs" / a.run / "config.json").read_text())
    q_path = pathlib.Path(tempfile.mkdtemp()) / "model_int8.onnx"
    quantize_dynamic(a.onnx, str(q_path), weight_type=QuantType.QInt8)
    ds = ISICDataset("pad_ufes_20", "test", target="triage")
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    res = {"run": a.run, "n": len(ds), "variants": {}}
    preds = {}
    for tag, path in (("fp32", a.onnx), ("int8_dynamic", str(q_path))):
        try:
            sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            logits, y = run_all(sess, loader)
        except Exception as e:  # noqa: BLE001
            res["variants"][tag] = {"error": str(e)[:300]}
            continue
        pred = collapse_logits_to_triage(logits, cfg["class_names"]).argmax(1)
        rep = metrics.report(y, pred, list(labels.TRIAGE))
        preds[tag] = pred
        res["variants"][tag] = {
            "size_mb": round(pathlib.Path(path).stat().st_size / 1e6, 2),
            "latency_ms_median": latency(sess, next(iter(loader))[0][:1].numpy()),
            "accuracy": round(rep["accuracy"], 4), "macro_f1": round(rep["macro_f1"], 4),
            "malignant_recall": round(rep["per_class"]["malignant"]["recall"], 4)}
    if len(preds) == 2:
        res["triage_argmax_agreement"] = round(float((preds["fp32"] == preds["int8_dynamic"]).mean()), 4)
    (ROOT / "results" / "eval" / f"{a.run}__onnx_int8.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
