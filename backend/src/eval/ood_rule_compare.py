"""Compare two rules for "I don't recognise this image" on real lesion photos.

    python backend/src/eval/ood_rule_compare.py --run pad_ft_effb0_phoneaug

  original:  unfamiliar  <=>  features far from every training class (ood_score > threshold)
  gated:     unfamiliar  <=>  far AND the top lesion-type probability is below 0.5
             (an edit the owner is testing in demo/inference.py, not yet committed)

Every test image here IS a real skin lesion, so any "unfamiliar" flag on them is a false
alarm, and this script can only measure that side. How often each rule catches a real
non-lesion photo (a scar, a rash, a random object) is NOT measured: there is no labelled
set of such photos. A rule with fewer false alarms may also miss more real non-lesions.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401,E402

import numpy as np  # noqa: E402

from data.dataset import ISICDataset  # noqa: E402
from demo.inference import _forward, load_run  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
GATE = 0.5


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="pad_ft_effb0_phoneaug")
    ap.add_argument("--collections", nargs="+", default=["pad_ufes_20", "ham10000"])
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    run = load_run(ROOT / "results" / "runs" / args.run)
    if run.ood is None:
        raise SystemExit(f"{args.run} has no ood.npz")
    out = {"meta": {"run": args.run, "split": args.split, "gate_top_prob": GATE,
                    "ood_threshold": float(run.ood["threshold"]),
                    "note": "false-alarm side only; catch rate on non-lesions not measured"},
           "results": {}}
    for coll in args.collections:
        ds = ISICDataset(coll, args.split, target="lesion_type")
        far, top = [], []
        for i in range(len(ds)):
            x, _ = ds[i]
            p, hit, _ = _forward(run, x[None])
            far.append(bool(hit))
            top.append(float(p.max()))
        far, top = np.asarray(far), np.asarray(top)
        gated = far & (top < GATE)
        out["results"][coll] = {
            "n": int(len(far)),
            "flagged_original": int(far.sum()),
            "flagged_original_rate": round(float(far.mean()), 4),
            "flagged_gated": int(gated.sum()),
            "flagged_gated_rate": round(float(gated.mean()), 4),
        }
        r = out["results"][coll]
        print(f"{coll:12} n={r['n']:5}  original {r['flagged_original']} "
              f"({r['flagged_original_rate']:.1%})  gated {r['flagged_gated']} "
              f"({r['flagged_gated_rate']:.1%})", flush=True)

    dest = ROOT / "results" / "eval" / f"{args.run}__ood_rule_compare.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
