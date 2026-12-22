"""How much of the dermatoscope -> phone drop is just a change in class mix?

    python backend/src/eval/prior_shift.py --run ham_effb0_colab

HAM10000 is mostly harmless naevi; PAD-UFES-20 is mostly carcinomas and keratoses. A model
trained on the first expects the first mix. Prior (label) shift correction multiplies each
class probability by target_prior / source_prior and renormalises (Saerens et al. 2002). It
fixes only the class-mix part of the drop; whatever is left is appearance shift (camera,
lighting, skin vs dermatoscope), which no re-weighting can repair.

Three variants, all collapsed to triage (benign / indeterminate / malignant) afterwards:
  none          the model as it is
  known priors  PAD-UFES-20 *train* class frequencies (labels used, an upper bound)
  EM            priors estimated from the unlabelled PAD test images by EM (no labels used)
The source prior is HAM10000's train class frequencies. Classes absent from PAD get a small
floor (1e-3 of a class) rather than zero, so the model can still output them.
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
from eval.evaluate import bootstrap_ci, collect_predictions  # noqa: E402
from train import metrics  # noqa: E402
from train.train import build_model, pick_device  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
FLOOR = 1e-3


def reweight(probs: np.ndarray, source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """p'(y|x) proportional to p(y|x) * target(y) / source(y)."""
    w = probs * (target / source)
    return w / w.sum(1, keepdims=True)


def em_priors(probs: np.ndarray, source: np.ndarray, iters: int = 200, tol: float = 1e-7):
    """Saerens-Latinne-Decaestecker EM: estimate target priors from unlabelled predictions."""
    target = source.copy()
    for _ in range(iters):
        post = reweight(probs, source, target)
        new = post.mean(0)
        if np.abs(new - target).max() < tol:
            target = new
            break
        target = new
    return np.maximum(target, FLOOR / len(target))


def priors(counts: np.ndarray) -> np.ndarray:
    p = np.maximum(counts / counts.sum(), FLOOR / len(counts))
    return p / p.sum()


def to_triage(probs: np.ndarray, type_names: list[str]) -> np.ndarray:
    out = np.zeros((len(probs), len(labels.TRIAGE)))
    for j, t in enumerate(type_names):
        out[:, labels.TRIAGE.index(labels.triage_of_type(t))] += probs[:, j]
    return out


def summarise(probs, y_true, type_names, tri):
    scores = to_triage(probs, type_names)
    y_pred = scores.argmax(1)
    rep = metrics.report(y_true, y_pred, tri)
    ci = bootstrap_ci(y_true, y_pred, tri, n_resamples=1000)["overall"]
    return {"accuracy": rep["accuracy"], "accuracy_ci95": ci["accuracy"],
            "macro_f1": rep["macro_f1"], "macro_f1_ci95": ci["macro_f1"],
            "malignant_recall": rep["per_class"]["malignant"]["recall"],
            "malignant_support": rep["per_class"]["malignant"]["support"],
            "predicted_share": {c: round(float((y_pred == i).mean()), 4) for i, c in enumerate(tri)}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="ham_effb0_colab")
    ap.add_argument("--source", default="ham10000")
    ap.add_argument("--target", default="pad_ufes_20")
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()

    run_dir = ROOT / "results" / "runs" / args.run
    config = json.loads((run_dir / "config.json").read_text())
    if config["target"] != "lesion_type":
        raise SystemExit("needs a lesion_type model")
    types = list(config["class_names"])
    model, _ = build_model(config["arch"], len(types))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    device = pick_device()
    model = model.to(device)

    def counts(collection: str, split: str) -> np.ndarray:
        ds = ISICDataset(collection, split, target="lesion_type")
        c = np.zeros(len(types))
        for r in ds.records:
            c[types.index(labels.lesion_type_of(r))] += 1
        return c

    src_prior = priors(counts(args.source, "train"))
    tgt_known = priors(counts(args.target, "train"))

    ds = ISICDataset(args.target, args.split, target="lesion_type")
    logits, _ = collect_predictions(model, DataLoader(ds, batch_size=32, num_workers=args.workers),
                                    device)
    probs = torch.softmax(torch.from_numpy(logits), 1).numpy()
    tri = list(labels.TRIAGE)
    y_true = np.asarray([tri.index(labels.triage_of(r)) for r in ds.records])

    tgt_em = em_priors(probs, src_prior)
    out = {
        "meta": {"run": args.run, "source": args.source, "target": args.target, "split": args.split,
                 "n": int(len(y_true)), "classes": types,
                 "floor_fraction": FLOOR,
                 "note": "re-weighting fixes class-mix shift only; the rest is appearance shift"},
        "priors": {"source_train": dict(zip(types, np.round(src_prior, 4).tolist())),
                   "target_train_known": dict(zip(types, np.round(tgt_known, 4).tolist())),
                   "target_em_estimate": dict(zip(types, np.round(tgt_em, 4).tolist())),
                   "target_test_true": dict(zip(types, np.round(counts(args.target, args.split)
                                                                / len(y_true), 4).tolist()))},
        "none": summarise(probs, y_true, types, tri),
        "known_priors": summarise(reweight(probs, src_prior, tgt_known), y_true, types, tri),
        "em_priors": summarise(reweight(probs, src_prior, tgt_em), y_true, types, tri),
    }
    base, known = out["none"], out["known_priors"]
    out["recovered"] = {
        "accuracy_gain_known": round(known["accuracy"] - base["accuracy"], 4),
        "accuracy_gain_em": round(out["em_priors"]["accuracy"] - base["accuracy"], 4),
        "macro_f1_gain_known": round(known["macro_f1"] - base["macro_f1"], 4),
        "macro_f1_gain_em": round(out["em_priors"]["macro_f1"] - base["macro_f1"], 4),
    }
    dest = ROOT / "results" / "eval" / f"{args.run}__{args.target}_{args.split}__prior_shift.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("none", "known_priors", "em_priors", "recovered")}, indent=2))
    print(f"wrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
