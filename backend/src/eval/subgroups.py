"""How the model does for different kinds of patient: skin type, age, sex, body site.

    python backend/src/eval/subgroups.py --run pad_ft_effb0_phoneaug --collection pad_ufes_20

Uses evaluate.py's own data path and model loading, and first checks that it reproduces
the committed confusion matrix for the same run, so every subgroup number is a slice of
the published result and not a new, slightly different one.

Reading the output honestly:
  - Every subgroup reports its size and its malignant count. Anything under
    LOW_SUPPORT examples is flagged; a metric on four images is an anecdote.
  - Subgroups differ in case mix (e.g. people whose skin type was recorded may have a
    different share of cancers), and overall accuracy moves with case mix alone. So
    per-class recall within each subgroup is reported next to accuracy, and the
    recorded/unrecorded cross-tab is printed so the mix is visible.
  - A gap whose 95% intervals overlap is not evidence of a difference.
  - In PAD-UFES-20, skin type and sex were recorded for biopsied cases (and some
    expert-consensus ones) but never for the consensus-only benign / pre-cancer cases,
    and every malignant case was biopsied. So "recorded vs unrecorded" is largely
    "biopsied vs not", and diagnosis_method is reported as its own slice.
"""

from __future__ import annotations

import argparse
import collections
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
from eval.evaluate import (LOW_SUPPORT, bootstrap_ci, collapse_logits_to_triage,  # noqa: E402
                           collect_predictions)
from train import metrics  # noqa: E402
from train.train import build_model, pick_device  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]


def _clinical(record) -> dict:
    return record.get("metadata", {}).get("clinical", {})


def fitzpatrick(record) -> str:
    v = _clinical(record).get("fitzpatrick_skin_type")
    if not v:
        return "unrecorded"
    v = str(v).strip().upper()
    return "V-VI" if v in ("V", "VI") else v


def skin_type_recorded(record) -> str:
    return "recorded" if _clinical(record).get("fitzpatrick_skin_type") else "unrecorded"


def age_band(record) -> str:
    a = _clinical(record).get("age_approx")
    if a is None:
        return "unrecorded"
    a = int(a)
    if a < 40:
        return "<40"
    if a < 60:
        return "40-59"
    if a < 80:
        return "60-79"
    return "80+"


def sex(record) -> str:
    return _clinical(record).get("sex") or "unrecorded"


def body_site(record) -> str:
    return _clinical(record).get("anatom_site_1") or "unrecorded"


def diagnosis_method(record) -> str:
    return _clinical(record).get("diagnosis_confirm_type") or "unrecorded"


SLICES = {
    "diagnosis_method": diagnosis_method,
    "fitzpatrick_skin_type": fitzpatrick,
    "skin_type_recorded": skin_type_recorded,
    "age_band": age_band,
    "sex": sex,
    "body_site": body_site,
}


def slice_report(y_true, y_pred, class_names, n_boot, seed=0):
    rep = metrics.report(y_true, y_pred, class_names)
    ci = bootstrap_ci(y_true, y_pred, class_names, n_resamples=n_boot, seed=seed)
    mal = labels.TRIAGE.index("malignant")
    n_mal = int((y_true == mal).sum())
    return {
        "n": int(len(y_true)),
        "n_malignant": n_mal,
        "class_support": {c: int(rep["per_class"][c]["support"]) for c in class_names},
        "accuracy": round(rep["accuracy"], 4),
        "accuracy_ci": ci["overall"]["accuracy"],
        "macro_f1": round(rep["macro_f1"], 4),
        "per_class_recall": {c: (round(rep["per_class"][c]["recall"], 4)
                                 if rep["per_class"][c]["support"] else None)
                             for c in class_names},
        "per_class_recall_ci": ci["per_class_recall"],
        "low_support": bool(len(y_true) < LOW_SUPPORT or n_mal < LOW_SUPPORT),
        "low_support_classes": [c for c in class_names
                                if 0 < rep["per_class"][c]["support"] < LOW_SUPPORT],
        "confusion_matrix": rep["confusion_matrix"],
    }


def anchor_check(run: str, collection: str, split: str, y_true, y_pred, class_names):
    """Compare against the committed evaluate.py output for the same run."""
    ref = ROOT / "results" / "eval" / f"{run}__{collection}_{split}__triage.json"
    if not ref.exists():
        return {"reference": None, "reproduces": None}
    committed = json.loads(ref.read_text())
    mine = metrics.report(y_true, y_pred, class_names)
    same = committed["confusion_matrix"] == mine["confusion_matrix"]
    return {
        "reference": str(ref.relative_to(ROOT)),
        "reproduces": same,
        "committed_accuracy": committed["accuracy"],
        "this_run_accuracy": round(mine["accuracy"], 4),
        "committed_confusion_matrix": committed["confusion_matrix"],
        "this_run_confusion_matrix": mine["confusion_matrix"],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--collection", default="pad_ufes_20")
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()

    run_dir = ROOT / "results" / "runs" / args.run
    config = json.loads((run_dir / "config.json").read_text())
    if config["target"] != "lesion_type":
        raise SystemExit("subgroups.py expects a lesion_type model (collapsed to triage)")

    device = pick_device()
    model, _ = build_model(config["arch"], len(config["class_names"]))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    model = model.to(device)

    ds = ISICDataset(args.collection, args.split, target="triage")
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=args.workers)
    logits, y_true = collect_predictions(model, loader, device)
    y_pred = collapse_logits_to_triage(logits, config["class_names"]).argmax(1)
    class_names = list(labels.TRIAGE)

    out = {
        "meta": {"run": args.run, "collection": args.collection, "split": args.split,
                 "low_support_threshold": LOW_SUPPORT, "n_bootstrap": args.bootstrap},
        "anchor": anchor_check(args.run, args.collection, args.split,
                               y_true, y_pred, class_names),
        "overall": slice_report(y_true, y_pred, class_names, args.bootstrap),
        "slices": {},
    }

    # How the case mix differs between people whose skin type was / was not recorded.
    mix = collections.defaultdict(lambda: collections.Counter())
    for r, t in zip(ds.records, y_true):
        mix[skin_type_recorded(r)][class_names[t]] += 1
    out["skin_type_recorded_by_class"] = {k: dict(v) for k, v in mix.items()}

    for name, fn in SLICES.items():
        keys = np.asarray([fn(r) for r in ds.records])
        out["slices"][name] = {}
        for value in sorted(set(keys)):
            m = keys == value
            out["slices"][name][value] = slice_report(y_true[m], y_pred[m], class_names,
                                                      args.bootstrap)

    dest = ROOT / "results" / "eval" / f"{args.run}__{args.collection}_{args.split}__subgroups.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")

    a = out["anchor"]
    print(f"anchor: reproduces committed result = {a['reproduces']} "
          f"(committed acc {a.get('committed_accuracy')}, this run {a.get('this_run_accuracy')})")
    print(f"case mix, skin type recorded vs not: {out['skin_type_recorded_by_class']}\n")
    for name, groups in out["slices"].items():
        print(f"== {name}")
        for value, s in groups.items():
            flag = "  LOW SUPPORT" if s["low_support"] else ""
            r = s["per_class_recall"]
            print(f"  {value:28} n={s['n']:4} mal={s['n_malignant']:3}  acc {s['accuracy']:.3f} "
                  f"{s['accuracy_ci']}  recall b/i/m {r['benign']} / {r['indeterminate']} / "
                  f"{r['malignant']}{flag}")
    print(f"\nwrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
