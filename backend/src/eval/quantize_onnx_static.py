"""Static (QDQ) INT8 quantisation of the exported ONNX model, calibrated on validation images.

    python backend/src/eval/quantize_onnx_static.py --onnx C:/.../model.onnx --run-dir C:/.../pad_ft_effb0_phoneaug

Dynamic quantisation broke the model (quantize_onnx.py: accuracy 0.23). Static quantisation
fixes activation ranges from real images instead: --calib-images validation photos (never test)
feed the calibrator, per-channel INT8 weights, QDQ format. The PAD test split is scored once
per variant (FP32 and INT8), with size, CPU latency and argmax agreement, as in quantize_onnx.py.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401,E402

import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,  # noqa: E402
                                      QuantType, quantize_static)
from torch.utils.data import DataLoader  # noqa: E402

from data import labels  # noqa: E402
from data.dataset import ISICDataset  # noqa: E402
from eval.evaluate import collapse_logits_to_triage  # noqa: E402
from eval.quantize_onnx import latency, run_all  # noqa: E402
from train import metrics  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]


class Reader(CalibrationDataReader):
    def __init__(self, name, batches):
        self.it = iter([{name: b} for b in batches])

    def get_next(self):
        return next(self.it, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--calib-images", type=int, default=200)
    ap.add_argument("--method", default="minmax", choices=["minmax", "percentile"])
    a = ap.parse_args()
    run_dir = pathlib.Path(a.run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    val = ISICDataset("pad_ufes_20", "val", target="triage")
    xs = [val[i][0].numpy()[None] for i in range(min(a.calib_images, len(val)))]
    name = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"]).get_inputs()[0].name
    q_path = pathlib.Path(tempfile.mkdtemp()) / "model_int8_static.onnx"
    quantize_static(a.onnx, str(q_path), Reader(name, xs), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True,
                    calibrate_method=CalibrationMethod.MinMax if a.method == "minmax"
                    else CalibrationMethod.Percentile)
    test = ISICDataset("pad_ufes_20", "test", target="triage")
    loader = DataLoader(test, batch_size=32, shuffle=False, num_workers=0)
    res = {"run": run_dir.name, "n": len(test), "calibration": f"{len(xs)} validation images, {a.method}",
           "variants": {}}
    preds = {}
    for tag, path in (("fp32", a.onnx), ("int8_static", str(q_path))):
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        logits, y = run_all(sess, loader)
        pred = collapse_logits_to_triage(logits, cfg["class_names"]).argmax(1)
        rep = metrics.report(y, pred, list(labels.TRIAGE))
        preds[tag] = pred
        res["variants"][tag] = {
            "size_mb": round(pathlib.Path(path).stat().st_size / 1e6, 2),
            "latency_ms_median": latency(sess, next(iter(loader))[0][:1].numpy()),
            "accuracy": round(rep["accuracy"], 4), "macro_f1": round(rep["macro_f1"], 4),
            "malignant_recall": round(rep["per_class"]["malignant"]["recall"], 4)}
    res["triage_argmax_agreement"] = round(float((preds["fp32"] == preds["int8_static"]).mean()), 4)
    dest = ROOT / "results" / "eval" / f"{run_dir.name}__onnx_int8_static.json"
    dest.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
