"""Export runs to ONNX for phones/browsers, check they match PyTorch, and time them on CPU.

    python backend/src/eval/export_onnx.py --runs pad_ft_effb0_phoneaug pad_ft_mbv3s_phoneaug

Per run: results/runs/<run>/model.onnx (gitignored, goes to the release), the max absolute
difference of logits and of softmax between PyTorch and ONNX Runtime on real PAD-UFES-20 test
images (not noise), whether the argmax agrees on every one, file size, and ONNX Runtime CPU
latency (batch 1, 10 warm-up + 50 timed passes, same protocol as benchmark.py). Writes
results/eval/onnx_export.json, and adds "onnx_latency_ms_median" to matching rows of
results/eval/benchmark.json.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401,E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from data.dataset import ISICDataset  # noqa: E402
from train.train import build_model  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]


def export(run: str, n_check: int) -> dict:
    import onnxruntime as ort

    run_dir = ROOT / "results" / "runs" / run
    cfg = json.loads((run_dir / "config.json").read_text())
    model, _ = build_model(cfg["arch"], len(cfg["class_names"]))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    model.eval()
    size = int(cfg.get("image_size", 224))
    path = run_dir / "model.onnx"
    torch.onnx.export(model, torch.randn(1, 3, size, size), str(path), input_names=["image"],
                      output_names=["logits"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])

    ds = ISICDataset("pad_ufes_20", "test", target="triage")
    idx = np.random.default_rng(0).choice(len(ds), min(n_check, len(ds)), replace=False)
    x = torch.stack([ds[int(i)][0] for i in idx])
    with torch.inference_mode():
        ref = model(x).numpy()
    out = sess.run(None, {"image": x.numpy()})[0]
    sm = lambda z: np.exp(z - z.max(1, keepdims=True)) / np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)

    one = x[:1].numpy()
    for _ in range(10):
        sess.run(None, {"image": one})
    times = []
    for _ in range(50):
        t = time.perf_counter()
        sess.run(None, {"image": one})
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    return {"run": run, "arch": cfg["arch"], "onnx_mb": round(path.stat().st_size / 1e6, 2),
            "opset": 17, "dynamic_batch": True, "images_checked": int(len(idx)),
            "max_abs_logit_diff": float(np.abs(ref - out).max()),
            "max_abs_softmax_diff": float(np.abs(sm(ref) - sm(out)).max()),
            "argmax_agrees_on_all": bool((ref.argmax(1) == out.argmax(1)).all()),
            "onnx_latency_ms_median": round(statistics.median(times), 2),
            "onnx_latency_ms_p90": round(times[int(0.9 * len(times)) - 1], 2)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["pad_ft_effb0_phoneaug", "pad_ft_mbv3s_phoneaug"])
    ap.add_argument("--n-check", type=int, default=64)
    args = ap.parse_args()
    rows = [export(r, args.n_check) for r in args.runs]
    for r in rows:
        print(r, flush=True)
    dest = ROOT / "results" / "eval" / "onnx_export.json"
    dest.write_text(json.dumps({"runtime": "onnxruntime CPU", "runs": rows}, indent=2) + "\n")
    bench = ROOT / "results" / "eval" / "benchmark.json"
    b = json.loads(bench.read_text())
    for r in rows:
        for row in b["runs"]:
            if row["run"] == r["run"]:
                row["onnx_latency_ms_median"] = r["onnx_latency_ms_median"]
                row["onnx_latency_ms_p90"] = r["onnx_latency_ms_p90"]
                row["onnx_mb"] = r["onnx_mb"]
    bench.write_text(json.dumps(b, indent=2) + "\n")
    print(f"wrote {dest.relative_to(ROOT)} and updated benchmark.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
