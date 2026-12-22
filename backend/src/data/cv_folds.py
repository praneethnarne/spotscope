"""5-fold patient-grouped cross-validation folds for PAD-UFES-20, without touching the committed split.

    python backend/src/data/cv_folds.py

Same logic as split.py (StratifiedGroupKFold on the triage label, grouped by patient, seed 42),
but 5 outer folds. For fold k: test = fold k; val = one sixth of the rest, cut the same way as
split.py; train = everything else. For each fold a collection folder data/pad_cv_f<k>/ is made
(metadata copy, splits.json, images link to data/pad_ufes_20/images) so train.py, evaluate.py
and the rest run unchanged with --collection pad_cv_f<k>. Those folders stay out of git; the
assignment is saved to results/eval/pad_cv_folds.json.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

from data import labels  # noqa: E402
from data.split import SEED, VAL_FOLDS, group_key  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
K = 5


def folds(records, unit="patient"):
    y = [labels.triage_of(r) for r in records]
    g = [group_key(r, unit) for r in records]
    idx = list(range(len(records)))
    out = []
    for rest_idx, test_idx in StratifiedGroupKFold(K, shuffle=True, random_state=SEED).split(idx, y, g):
        rest_y = [y[i] for i in rest_idx]
        rest_g = [g[i] for i in rest_idx]
        tr, va = next(StratifiedGroupKFold(VAL_FOLDS, shuffle=True, random_state=SEED)
                      .split(list(range(len(rest_idx))), rest_y, rest_g))
        assign = {records[rest_idx[p]]["isic_id"]: "train" for p in tr}
        assign.update({records[rest_idx[p]]["isic_id"]: "val" for p in va})
        assign.update({records[i]["isic_id"]: "test" for i in test_idx})
        out.append(assign)
    return out


def link(src: pathlib.Path, dst: pathlib.Path):
    if dst.exists():
        return
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "mklink", "/J", str(dst), str(src)], check=True,
                       stdout=subprocess.DEVNULL)
    else:
        os.symlink(src, dst, target_is_directory=True)


def main() -> int:
    base = ROOT / "data" / "pad_ufes_20"
    records = json.loads((base / "metadata.json").read_text())
    fs = folds(records)
    for k, a in enumerate(fs):
        d = ROOT / "data" / f"pad_cv_f{k}"
        d.mkdir(exist_ok=True)
        shutil.copy(base / "metadata.json", d / "metadata.json")
        (d / "splits.json").write_text(json.dumps({"seed": SEED, "split_unit": "patient",
                                                   "cv_fold": k, "assignment": a}))
        link(base / "images", d / "images")
    dest = ROOT / "results" / "eval" / "pad_cv_folds.json"
    dest.write_text(json.dumps({"k": K, "seed": SEED, "unit": "patient",
                                "assignment": [a for a in fs]}) + "\n")
    for k, a in enumerate(fs):
        tri = {}
        for r in records:
            if a[r["isic_id"]] == "test":
                t = labels.triage_of(r)
                tri[t] = tri.get(t, 0) + 1
        print(f"fold {k}: train {sum(v == 'train' for v in a.values())} val {sum(v == 'val' for v in a.values())} "
              f"test {sum(v == 'test' for v in a.values())}  test triage {tri}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
