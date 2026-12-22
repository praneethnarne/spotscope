"""Input-quality gate: refuse blurry, dark or washed-out photos before the model sees them.

    python backend/src/eval/quality_gate.py --run pad_ft_effb0_phoneaug

Three numbers computed from the photo itself (no new data, no learning):
  sharpness  variance of the Laplacian of the 224x224 grey image (low = blurry)
  luma       mean grey level 0..255 (low = too dark, high = too bright)
  clipped    share of pixels at >= 250 or <= 5 (blown highlights / crushed shadows)
Thresholds are the 2nd percentile of sharpness and the 1st / 99th percentiles of luma and
clipped share on CLEAN PAD-UFES-20 *validation* images, so about 3-6% of good photos are
turned away by construction; the test split is only used to measure.

Measured on the test split with robustness.py's seeded damage at severities 1-3: how often
each damage trips the gate (clean photos give the false-rejection rate), and the model's
triage accuracy on damaged photos that PASS the gate against all damaged photos. Damage the
gate cannot see (colour cast, rotation, ...) is reported too, as it is: not caught.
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
from PIL import Image  # noqa: E402

from data.dataset import ISICDataset  # noqa: E402
from eval.evaluate import collapse_logits_to_triage  # noqa: E402
from eval.robustness import DAMAGE, SEED, load  # noqa: E402
from train.train import pick_device  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
SIDE = 224


def quality(img: Image.Image) -> dict:
    """The three gate numbers for one PIL image."""
    g = np.asarray(img.convert("L").resize((SIDE, SIDE), Image.BILINEAR), dtype=np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return {"sharpness": float(lap.var()), "luma": float(g.mean()),
            "clipped": float(((g >= 250) | (g <= 5)).mean())}


def fit_thresholds(vals: list[dict], sharp_pct: float = 2, luma_tail: float = 1,
                   clip_pct: float = 99) -> dict:
    """Percentiles of CLEAN VALIDATION photos: sharpness_min at sharp_pct, luma band at
    [luma_tail, 100 - luma_tail], clipped_max at clip_pct."""
    s = np.array([v["sharpness"] for v in vals])
    l = np.array([v["luma"] for v in vals])
    c = np.array([v["clipped"] for v in vals])
    return {"sharpness_min": float(np.percentile(s, sharp_pct)),
            "luma_min": float(np.percentile(l, luma_tail)),
            "luma_max": float(np.percentile(l, 100 - luma_tail)),
            "clipped_max": float(np.percentile(c, clip_pct))}


def flags(q: dict, th: dict) -> list[str]:
    out = []
    if q["sharpness"] < th["sharpness_min"]:
        out.append("blurry")
    if q["luma"] < th["luma_min"]:
        out.append("too_dark")
    if q["luma"] > th["luma_max"]:
        out.append("too_bright")
    if q["clipped"] > th["clipped_max"]:
        out.append("clipped")
    return out


def raw_image(ds: ISICDataset, i: int) -> Image.Image:
    with Image.open(ds.images / f"{ds.records[i]['isic_id']}.jpg") as im:
        return im.convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="pad_ft_effb0_phoneaug")
    ap.add_argument("--collection", default="pad_ufes_20")
    ap.add_argument("--sharp-pct", type=float, default=2)
    ap.add_argument("--luma-tail", type=float, default=1, help="luma band is [tail, 100-tail] percentiles")
    ap.add_argument("--clip-pct", type=float, default=99)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    val = ISICDataset(args.collection, "val", target="triage")
    th = fit_thresholds([quality(raw_image(val, i)) for i in range(len(val))],
                        args.sharp_pct, args.luma_tail, args.clip_pct)
    print("thresholds", {k: round(v, 3) for k, v in th.items()}, flush=True)

    test = ISICDataset(args.collection, "test", target="triage")
    device = pick_device()
    model, classes = load(args.run, device)
    y = np.array([test.class_to_idx[test.label_of(r)] for r in test.records])
    n = len(test)

    def evaluate(name, fn, sev):
        tens, passed, why = [], [], []
        for i in range(n):
            img = raw_image(test, i)
            if fn is not None:
                img = fn(img, sev, np.random.default_rng([SEED, i, sev]))
            f = flags(quality(img), th)
            passed.append(not f)
            why.append(f)
            tens.append(test.transform(img))
        preds = []
        with torch.no_grad():
            for k in range(0, n, 64):
                lg = model(torch.stack(tens[k:k + 64]).to(device)).cpu().numpy()
                preds.append(collapse_logits_to_triage(lg, classes).argmax(1))
        preds = np.concatenate(preds)
        passed = np.array(passed)
        right = preds == y
        by = {}
        for f in ("blurry", "too_dark", "too_bright", "clipped"):
            by[f] = round(float(np.mean([f in w for w in why])), 4)
        return {"flagged": round(float(1 - passed.mean()), 4), "flagged_by": by,
                "accuracy_all": round(float(right.mean()), 4),
                "accuracy_passed": round(float(right[passed].mean()), 4) if passed.any() else None,
                "accuracy_flagged": round(float(right[~passed].mean()), 4) if (~passed).any() else None,
                "n_passed": int(passed.sum())}

    res = {"clean@0": evaluate("clean", None, 0)}
    print("clean", res["clean@0"], flush=True)
    for name, fn in DAMAGE.items():
        for s in (1, 2, 3):
            res[f"{name}@{s}"] = evaluate(name, fn, s)
            r = res[f"{name}@{s}"]
            print(f"{name}@{s} flagged {r['flagged']} acc all {r['accuracy_all']} passed {r['accuracy_passed']}",
                  flush=True)
    out = {"meta": {"run": args.run, "collection": args.collection, "n_test": n, "n_val_for_thresholds": len(val),
                    "thresholds": {k: round(v, 4) for k, v in th.items()},
                    "rule": f"p{args.sharp_pct} sharpness, p{args.luma_tail}/p{100 - args.luma_tail} luma, p{args.clip_pct} clipped share, all on clean val",
                    "intended_for": ["blur", "low_resolution", "dim_light", "over_exposure"]},
           "false_rejection_clean_test": res["clean@0"]["flagged"], "results": res}
    dest = ROOT / "results" / "eval" / f"{args.run}__{args.collection}_test__quality_gate{args.tag}.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
