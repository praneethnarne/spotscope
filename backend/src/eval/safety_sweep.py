"""How much does a safer rule cost? Abstention and malignant-probability rules, tuned on validation.

    python backend/src/eval/safety_sweep.py --run pad_ft_effb0_phoneaug \
        --run-dir C:/.../results/runs/pad_ft_effb0_phoneaug --collection pad_ufes_20

Two rules, both with thresholds chosen on the VALIDATION split only and then reported once
on TEST (the deployed model has already been seen on test, so this is a description of the
trade-off, not a fresh model selection):
  abstain : decline when the top triage probability < t (the deployed rule). A malignant
            case counts as caught if it is predicted malignant or declined.
  refer   : send the case to a doctor when P(malignant) >= t, regardless of the top class.
            A malignant case is caught if referred or predicted malignant.
For each target of malignant caught-or-referred (0.90, 0.95, 0.98) it reports the threshold,
the share of ALL images that end up referred/declined, and the benign images that are
referred/declined (the workload cost). Temperature is fitted on validation as in calibrate.py.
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

from data import labels  # noqa: E402
from data.dataset import ISICDataset  # noqa: E402
from eval.calibrate import fit_temperature, triage_probs  # noqa: E402
from eval.evaluate import collect_predictions  # noqa: E402
from train.train import ARCHS, pick_device  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
MAL = labels.TRIAGE.index("malignant")
BEN = labels.TRIAGE.index("benign")
GRID = np.round(np.arange(0.05, 1.0, 0.01), 2)


def stats(p, y, rule, t):
    pred = p.argmax(1)
    flagged = (p.max(1) < t) if rule == "abstain" else (p[:, MAL] >= t)
    mal = y == MAL
    ben = y == BEN
    caught = mal & (flagged | (pred == MAL))
    return {
        "threshold": float(t),
        "malignant_caught_or_referred": float(caught[mal].mean()),
        "share_of_images_referred": float(flagged.mean()),
        "benign_referred": float(flagged[ben].mean()) if ben.any() else None,
        "benign_called_malignant_unreferred": float(((pred == MAL) & ~flagged)[ben].mean()),
        "n": int(len(y)), "n_malignant": int(mal.sum()), "n_benign": int(ben.sum()),
    }


def pick(p, y, rule, target):
    # abstain: lowest t (fewest declined) meeting the target; refer: highest t meeting it
    grid = GRID if rule == "abstain" else GRID[::-1]
    for t in grid:
        if stats(p, y, rule, t)["malignant_caught_or_referred"] >= target:
            return float(t), True
    return float(grid[-1]), False


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--collection", default="pad_ufes_20")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()

    run_dir = pathlib.Path(a.run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    names = config["class_names"]
    builder, _ = ARCHS[config["arch"]]
    model = builder(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(names))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    device = pick_device()
    model = model.to(device).eval()

    def logits(split):
        ds = ISICDataset(a.collection, split, target="lesion_type",
                         image_size=config.get("image_size", 224))
        lg, yt = collect_predictions(model, DataLoader(ds, batch_size=64, num_workers=a.workers), device)
        y = np.array([labels.TRIAGE.index(labels.triage_of_type(names[i])) for i in yt])
        return lg, yt, y

    vl, vt, vy = logits("val")
    tl, _, ty = logits("test")
    T = fit_temperature(vl, vt)
    vp, tp = triage_probs(vl, names, T), triage_probs(tl, names, T)

    out = {"meta": {"run": a.run, "collection": a.collection, "temperature": round(T, 4),
                    "thresholds_fitted_on": "val", "test_seen_before": True}, "rules": {}}
    for rule in ("abstain", "refer"):
        out["rules"][rule] = {}
        for target in (0.90, 0.95, 0.98):
            t, met = pick(vp, vy, rule, target)
            out["rules"][rule][str(target)] = {
                "threshold": t, "met_on_val": met,
                "val": stats(vp, vy, rule, t), "test": stats(tp, ty, rule, t)}
    dest = ROOT / "results" / "eval" / f"{a.run}__{a.collection}_safety_sweep.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    for rule, d in out["rules"].items():
        print(rule)
        for tg, r in d.items():
            s = r["test"]
            print(f"  target {tg}: t={r['threshold']:.2f} val-met={r['met_on_val']}  TEST caught "
                  f"{s['malignant_caught_or_referred']:.3f}  referred {s['share_of_images_referred']:.3f} "
                  f"benign referred {s['benign_referred']:.3f}")
    print("wrote", dest.relative_to(ROOT))


if __name__ == "__main__":
    main()
