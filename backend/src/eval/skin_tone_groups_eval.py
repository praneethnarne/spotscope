"""Does the Level 1 group model work as well on dark skin? SCIN test images by skin tone.

    python backend/src/eval/skin_tone_groups_eval.py --run groups_effb2 \
        --run-dir C:/.../results/runs/groups_effb2

SCIN rater labels give each image a Fitzpatrick type (FST1-6, or unknown) and a Monk tone
(1-10, or unknown). On the SCIN test split (case-level split, SCIN images only) this reports,
per skin-tone bucket: n, accuracy (bootstrap 95% CI), macro recall over the groups present,
and the share the calibrated abstention rule would answer, with accuracy on those answered.
Fitzpatrick is labelled by SCIN's raters, not measured; unknown is large, so buckets are
small. Differences are descriptive: with a few dozen images in the darkest bucket, the CI
says more than the point estimate.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401,E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from data.group_dataset import GroupDataset  # noqa: E402
from eval.evaluate import collect_predictions  # noqa: E402
from train.train import ARCHS, pick_device  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
FST_BUCKET = {"FST1": "I-II", "FST2": "I-II", "FST3": "III-IV", "FST4": "III-IV",
              "FST5": "V-VI", "FST6": "V-VI"}


def monk_bucket(v):
    if not v:
        return "unknown"
    return "light 1-3" if int(v) <= 3 else "medium 4-6" if int(v) <= 6 else "dark 7-10"


def ci(v, seed=0):
    v = np.asarray(v, float)
    if len(v) < 2:
        return None
    b = np.random.default_rng(seed).integers(0, len(v), (2000, len(v)))
    lo, hi = np.percentile(v[b].mean(1), [2.5, 97.5])
    return [round(float(lo), 3), round(float(hi), 3)]


def summarise(correct, answered, y, pred, n_classes):
    rec = [float((pred[y == c] == c).mean()) for c in range(n_classes) if (y == c).any()]
    ans = answered.astype(bool)
    return {"n": int(len(y)),
            "accuracy": round(float(correct.mean()), 4), "accuracy_ci95": ci(correct),
            "macro_recall": round(float(np.mean(rec)), 4),
            "answered_share": round(float(ans.mean()), 4),
            "accuracy_on_answered": round(float(correct[ans].mean()), 4) if ans.any() else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()

    run_dir = pathlib.Path(a.run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    cal = json.loads((run_dir / "calibration.json").read_text())
    n_cls = len(config["class_names"])
    builder, _ = ARCHS[config["arch"]]
    model = builder(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, n_cls)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    device = pick_device()
    model = model.to(device).eval()

    ds = GroupDataset("test", image_size=config.get("image_size", 224), sources=("scin",))
    lg, y = collect_predictions(model, DataLoader(ds, batch_size=64, num_workers=a.workers), device)
    p = torch.softmax(torch.from_numpy(lg).float() / cal["temperature"], 1).numpy()
    pred, conf = p.argmax(1), p.max(1)
    answered = conf >= cal["threshold"]
    correct = (pred == y).astype(float)

    manifest = {r["image"]: r for r in json.loads((ROOT / "data/scin/manifest.json").read_text())}
    rows = [manifest[path.name] for path, _, _ in ds.items]
    fst = np.array([FST_BUCKET.get(r["fitzpatrick_skin_type"], "unknown") for r in rows])
    monk = np.array([monk_bucket(r["monk_skin_tone_us"]) for r in rows])

    out = {"meta": {"run": a.run, "split": "test", "source": "SCIN only", "n": int(len(y)),
                    "threshold": cal["threshold"], "temperature": cal["temperature"]},
           "overall": summarise(correct, answered, y, pred, n_cls), "fitzpatrick": {}, "monk": {}}
    for name, arr, key in (("fitzpatrick", fst, "fitzpatrick"), ("monk", monk, "monk")):
        for b in sorted(set(arr)):
            m = arr == b
            out[key][b] = summarise(correct[m], answered[m], y[m], pred[m], n_cls)
    dest = ROOT / "results" / "eval" / f"{a.run}__scin_skin_tone.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print("overall", out["overall"])
    for k in ("fitzpatrick", "monk"):
        for b, s in out[k].items():
            print(f"{k:11} {b:11} n={s['n']:4} acc {s['accuracy']:.3f} {s['accuracy_ci95']} answered {s['answered_share']:.2f} acc_ans {s['accuracy_on_answered']}")
    print("wrote", dest.relative_to(ROOT))


if __name__ == "__main__":
    main()
