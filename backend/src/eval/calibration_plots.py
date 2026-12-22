"""Reliability diagrams, drawn from data (never typed numbers).

    python backend/src/eval/calibration_plots.py

Bins come from the saved calibration JSON ("reliability_test", before and after temperature
scaling) for the lesion-type runs. Level 1 runs do not save their bins, so for groups_effb2 the
test logits are recomputed and binned with the same ece() as calibrate.py, using the saved
temperature. Each panel plots, per confidence bin, the share of predictions that were right
against the model's mean confidence; the diagonal is perfect calibration. Dot area is the
bin's count, and the printed ECE is read from the same file.
"""
from __future__ import annotations

import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401,E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
EVAL = ROOT / "results" / "eval"

RUNS = [
    ("pad_ufes_20", "pad_ft_effb0_phoneaug", "pad_ft_effb0_phoneaug__pad_ufes_20_calibration.json",
     "Phone photos, triage (deployed model)"),
    ("ham10000", "ham_effb0_colab", "ham_effb0_colab__ham10000_calibration.json",
     "Dermatoscope, triage"),
    ("groups", "groups_effb2", "groups_effb2__groups_calibration.json",
     "Level 1 body-area/lesion groups"),
]


def group_bins(run: str, temperature: float):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from data.level2_dataset import dataset_for
    from eval.calibrate import ece
    from eval.evaluate import collect_predictions
    from train.train import build_model, pick_device

    run_dir = ROOT / "results" / "runs" / run
    cfg = json.loads((run_dir / "config.json").read_text())
    model, _ = build_model(cfg["arch"], len(cfg["class_names"]))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    device = pick_device()
    lg, y = collect_predictions(model.to(device),
                                DataLoader(dataset_for(cfg["collection"], "test"), batch_size=64,
                                           num_workers=0), device)
    out = {}
    for name, t in (("before", 1.0), ("after", temperature)):
        p = torch.softmax(torch.from_numpy(lg).float() / t, 1).numpy()
        e, bins = ece(p, y)
        out[name] = (bins, e)
    return out


def main() -> int:
    fig, axes = plt.subplots(len(RUNS), 2, figsize=(7.2, 3.4 * len(RUNS)), sharex=True, sharey=True)
    summary = {}
    for row, (_, run, fname, title) in enumerate(RUNS):
        d = json.loads((EVAL / fname).read_text())
        if "reliability_test" in d:
            data = {k: (d["reliability_test"][k], d["ece_triage"][k]["test"]) for k in ("before", "after")}
        else:
            data = group_bins(run, d["temperature"])
        summary[run] = {k: {"ece_test": round(float(v[1]), 4),
                            "bins": v[0]} for k, v in data.items()}
        for col, k in enumerate(("before", "after")):
            ax = axes[row, col]
            bins, e = data[k]
            conf = [b["mean_confidence"] for b in bins if b["n"]]
            acc = [b["accuracy"] for b in bins if b["n"]]
            n = [b["n"] for b in bins if b["n"]]
            ax.plot([0, 1], [0, 1], "--", color="#888", lw=1)
            ax.plot(conf, acc, "-", color="#2a6", lw=1)
            ax.scatter(conf, acc, s=[20 + 300 * v / max(n) for v in n], color="#2a6", alpha=.8, zorder=3)
            ax.set_title(f"{title}\n{'raw' if k == 'before' else 'temperature-scaled'}  ECE {e:.3f}",
                         fontsize=8)
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            if row == len(RUNS) - 1:
                ax.set_xlabel("mean confidence")
            if col == 0:
                ax.set_ylabel("share correct")
    fig.tight_layout()
    dest = ROOT / "results" / "figures" / "reliability_diagrams.png"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=140)
    (EVAL / "reliability_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"wrote {dest.relative_to(ROOT)} and results/eval/reliability_summary.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
