"""Size and speed of trained runs: how heavy is each model to ship and to run?

    python backend/src/eval/benchmark.py --runs pad_ft_effb0_phoneaug pad_ft_mbv3s_phoneaug pad_ft_r18_phoneaug

Per run: parameter count, size of best.pt on disk (MB), and CPU latency in ms per
image at batch size 1 (10 warm-up passes, then 50 timed passes; median and p90
reported). Latency depends on the machine, so the CPU, thread count and torch
version are written next to the numbers. Writes results/eval/benchmark.json.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import platform
import statistics
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401,E402

import torch  # noqa: E402

from train.train import build_model  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
WARMUP, TIMED = 10, 50


def bench(run: str) -> dict:
    run_dir = ROOT / "results" / "runs" / run
    config = json.loads((run_dir / "config.json").read_text())
    model, _ = build_model(config["arch"], len(config["class_names"]))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    model.eval()
    size = int(config.get("image_size", 224))
    x = torch.randn(1, 3, size, size)
    times = []
    with torch.inference_mode():
        for i in range(WARMUP + TIMED):
            t0 = time.perf_counter()
            model(x)
            if i >= WARMUP:
                times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    return {
        "run": run,
        "arch": config["arch"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "best_pt_mb": round((run_dir / "best.pt").stat().st_size / 2**20, 2),
        "input_size": size,
        "latency_ms_median": round(statistics.median(times), 2),
        "latency_ms_p90": round(times[int(0.9 * len(times)) - 1], 2),
        "timed_passes": TIMED,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    out = {
        "machine": {"cpu": platform.processor() or platform.machine(),
                    "threads": torch.get_num_threads(),
                    "torch": torch.__version__, "os": platform.platform()},
        "batch_size": 1, "warmup_passes": WARMUP,
        "runs": [bench(r) for r in args.runs],
    }
    path = ROOT / "results" / "eval" / "benchmark.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2) + "\n")
    for r in out["runs"]:
        print(f"{r['run']:28s} {r['parameters']:>11,d} params  {r['best_pt_mb']:7.2f} MB  "
              f"{r['latency_ms_median']:7.2f} ms median  {r['latency_ms_p90']:7.2f} ms p90")
    print(f"\nwrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
