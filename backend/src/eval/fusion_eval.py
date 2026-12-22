"""Fusion vs the image-only deployed model on the PAD-UFES-20 phone test split.

    python backend/src/eval/fusion_eval.py --run pad_fusion_effb0 --baseline pad_ft_effb0_phoneaug

Triage (benign / indeterminate / malignant) after collapsing lesion-type probabilities, same
as evaluate.py. Reports baseline, fusion with the real answers, and fusion with the answers
shuffled across test images (a check that gains come from the answers, not from retraining),
plus an exact McNemar test and a paired bootstrap CI of the accuracy gain on the same images.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from math import comb

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401,E402

from data import labels  # noqa: E402
from data.dataset import ISICDataset  # noqa: E402
from data.fusion import FusionDataset, FusionNet  # noqa: E402
from eval.evaluate import collapse_logits_to_triage  # noqa: E402
from train import metrics  # noqa: E402
from train.train import build_model, pick_device  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]


@torch.no_grad()
def predict(model, ds, device, workers=0):
    model.eval()
    out, ys = [], []
    for x, y in DataLoader(ds, batch_size=64, shuffle=False, num_workers=workers):
        if isinstance(x, (list, tuple)):
            x = type(x)(t.to(device) for t in x)
        else:
            x = x.to(device)
        out.append(model(x).cpu())
        ys.extend(y.tolist())
    return torch.cat(out).numpy(), np.asarray(ys)


def load(run, device):
    cfg = json.loads((ROOT / "results" / "runs" / run / "config.json").read_text())
    model, _ = build_model(cfg["arch"], len(cfg["class_names"]))
    if cfg.get("fusion"):
        model = FusionNet(model, len(cfg["class_names"]))
    model.load_state_dict(torch.load(ROOT / "results" / "runs" / run / "best.pt", map_location="cpu"))
    return model.to(device).eval(), cfg["class_names"]


def summary(y, p):
    r = metrics.report(y, p, list(labels.TRIAGE))
    return {"accuracy": round(r["accuracy"], 4), "macro_f1": round(r["macro_f1"], 4),
            "malignant_recall": round(r["per_class"]["malignant"]["recall"], 4)}


def mcnemar(y, pa, pb):
    b = int(((pa == y) & (pb != y)).sum())
    c = int(((pa != y) & (pb == y)).sum())
    n, k = b + c, min(b, c)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"only_fusion_right": b, "only_baseline_right": c, "mcnemar_p": round(p, 4)}


def paired_ci(y, pa, pb, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ca, cb = (pa == y).astype(float), (pb == y).astype(float)
    idx = rng.integers(0, len(y), (n, len(y)))
    d = ca[idx].mean(1) - cb[idx].mean(1)
    return {"diff": round(float(ca.mean() - cb.mean()), 4),
            "ci95": [round(float(v), 4) for v in np.percentile(d, [2.5, 97.5])]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="pad_fusion_effb0")
    ap.add_argument("--baseline", default="pad_ft_effb0_phoneaug")
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    device = pick_device()

    fus, classes = load(args.run, device)
    base, bclasses = load(args.baseline, device)
    ds = FusionDataset(args.split)
    plain = ISICDataset("pad_ufes_20", args.split, target="lesion_type")
    assert [r["isic_id"] for r in ds.records] == [r["isic_id"] for r in plain.records]

    lf, y = predict(fus, ds, device, args.workers)
    lb, y2 = predict(base, plain, device, args.workers)
    assert (y == y2).all()
    ds.shuffle_answers = list(np.random.default_rng(0).permutation(len(ds)))
    ls, _ = predict(fus, ds, device, args.workers)

    tri = lambda lg, cl: collapse_logits_to_triage(lg, cl).argmax(1)  # noqa: E731
    ty = np.asarray([labels.TRIAGE.index(labels.triage_of_type(classes[t])) for t in y])
    pf, pb, ps = tri(lf, classes), tri(lb, bclasses), tri(ls, classes)
    out = {"meta": {"run": args.run, "baseline": args.baseline, "split": args.split,
                    "n": int(len(y))},
           "baseline": summary(ty, pb), "fusion": summary(ty, pf),
           "fusion_answers_shuffled": summary(ty, ps),
           "fusion_vs_baseline": {**paired_ci(ty, pf, pb), **mcnemar(ty, pf, pb)},
           "lesion_type_accuracy": {"baseline": round(float((lb.argmax(1) == y).mean()), 4),
                                    "fusion": round(float((lf.argmax(1) == y).mean()), 4)}}
    dest = ROOT / "results" / "eval" / f"{args.run}__{args.split}__fusion_vs_baseline.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
