"""Ensemble and test-time augmentation, evaluation only (no training).

    python backend/src/eval/ensemble_tta.py --weights-root results/runs \
        --runs pad_ft_effb0_phoneaug pad_ft_effb2_phoneaug

Candidates (all on triage probabilities, softmax averaged):
  single (first run), single+TTA, ensemble, ensemble+TTA.
TTA = original + horizontal flip + vertical flip. Candidates are ranked on the validation
split; the test split is scored once for every candidate and all of them are reported.
McNemar (exact) compares each candidate with the first run's plain prediction.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401,E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import binomtest  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from data import labels  # noqa: E402
from data.dataset import ISICDataset  # noqa: E402
from eval.evaluate import collapse_logits_to_triage  # noqa: E402
from train import metrics  # noqa: E402
from train.train import build_model, pick_device  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]


def probs(model, loader, device, tta: bool):
    outs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            views = [x] + ([torch.flip(x, [3]), torch.flip(x, [2])] if tta else [])
            p = torch.stack([torch.softmax(model(v), 1) for v in views]).mean(0)
            outs.append(p.cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(outs), np.concatenate(ys)


def to_triage(p, names):
    return collapse_logits_to_triage(np.log(np.clip(p, 1e-9, 1)), names)


def mcnemar(y, a, b):
    ra, rb = a == y, b == y
    n01, n10 = int((ra & ~rb).sum()), int((~ra & rb).sum())  # n01: only candidate right
    p = 1.0 if n01 + n10 == 0 else binomtest(min(n01, n10), n01 + n10, 0.5).pvalue
    return {"only_candidate_right": n01, "only_baseline_right": n10, "p": round(float(p), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--weights-root", default=str(ROOT / "results" / "runs"))
    ap.add_argument("--collection", default="pad_ufes_20")
    ap.add_argument("--tag", default="ensemble_tta")
    a = ap.parse_args()
    device = pick_device()
    models, names = [], None
    for r in a.runs:
        cfg = json.loads((ROOT / "results" / "runs" / r / "config.json").read_text())
        m, _ = build_model(cfg["arch"], len(cfg["class_names"]))
        m.load_state_dict(torch.load(pathlib.Path(a.weights_root) / r / "best.pt", map_location="cpu"))
        models.append(m.to(device).eval())
        names = names or cfg["class_names"]
    res = {}
    for split in ("val", "test"):
        ds = ISICDataset(a.collection, split, target="triage")
        loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
        cache, y = {}, None
        for tta in (False, True):
            t0 = time.perf_counter()
            per = []
            for m in models:
                p, y = probs(m, loader, device, tta)
                per.append(to_triage(p, names) if False else p)
            cache[tta] = (per, time.perf_counter() - t0)
        cands = {}
        for tta in (False, True):
            per = cache[tta][0]
            cands["single" + ("+tta" if tta else "")] = per[0]
            if len(per) > 1:
                cands["ensemble" + ("+tta" if tta else "")] = np.mean(per, 0)
        rows = {}
        for k, p in cands.items():
            pred = to_triage(p, names).argmax(1)
            rep = metrics.report(y, pred, list(labels.TRIAGE))
            rows[k] = {"accuracy": round(rep["accuracy"], 4), "macro_f1": round(rep["macro_f1"], 4),
                       "malignant_recall": round(rep["per_class"]["malignant"]["recall"], 4),
                       "pred": pred}
        base = rows["single"]["pred"]
        for k, r in rows.items():
            r["mcnemar_vs_single"] = mcnemar(y, r["pred"], base) if k != "single" else None
            del r["pred"]
        res[split] = {"n": int(len(y)), "candidates": rows,
                      "seconds_plain": round(cache[False][1], 1), "seconds_tta": round(cache[True][1], 1)}
    res["runs"] = a.runs
    res["forward_passes_per_image"] = {"single": 1, "single+tta": 3, "ensemble": len(a.runs),
                                       "ensemble+tta": 3 * len(a.runs)}
    out = ROOT / "results" / "eval" / f"{a.tag}.json"
    out.write_text(json.dumps(res, indent=1))
    for s in ("val", "test"):
        print(s, {k: (v["accuracy"], v["macro_f1"], v["malignant_recall"]) for k, v in res[s]["candidates"].items()})


if __name__ == "__main__":
    main()
