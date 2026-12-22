"""Deployed phone model on Fitzpatrick17k, by Fitzpatrick skin type.

    python backend/src/eval/fitzpatrick17k_eval.py --csv data/fitz17k/fitzpatrick17k.csv \
        --run-dir C:/.../results/runs/pad_ft_effb0_phoneaug

Labels: CC BY-NC-SA 3.0 (research use; images stay on their source sites and are fetched here
into data/fitz17k/images, out of git). Only images whose three_partition_label is benign or
malignant and that have a Fitzpatrick type are used; non-neoplastic conditions have no triage
equivalent. Images on unreachable hosts are skipped and counted. The model's 'indeterminate'
output counts as a miss for both classes (it is reported separately).
Caveat: atlas photos are a different domain from PAD-UFES-20 and the benign/malignant split is
the dataset's own, so absolute numbers are not comparable with PAD results; the comparison of
interest is across skin types.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import pathlib
import sys
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401,E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from data.labels import triage_of_type  # noqa: E402
from demo.inference import _forward, load_run, preprocess  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
GROUPS = {"I-II": ("1", "2"), "III-IV": ("3", "4"), "V-VI": ("5", "6")}


def fetch(row, folder):
    dest = folder / f"{row['md5hash']}.jpg"
    if dest.exists() and dest.stat().st_size > 1000:
        return True
    try:
        req = urllib.request.Request(row["url"], headers={"User-Agent": "Mozilla/5.0 (research)"})
        with urllib.request.urlopen(req, timeout=20) as r:
            data = r.read()
        Image.open(__import__("io").BytesIO(data)).convert("RGB").save(dest, quality=95)
        return True
    except Exception:  # noqa: BLE001
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    rows = [r for r in csv.DictReader(open(a.csv, encoding="utf-8"))
            if r["three_partition_label"] in ("benign", "malignant") and r["fitzpatrick_scale"] in "123456"
            and r["fitzpatrick_scale"]]
    folder = pathlib.Path(a.csv).parent / "images"
    folder.mkdir(exist_ok=True)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        ok = list(ex.map(lambda r: fetch(r, folder), rows))
    got = [r for r, k in zip(rows, ok) if k]
    run = load_run(a.run_dir)
    pred = []
    for r in got:
        x, _ = preprocess(Image.open(folder / f"{r['md5hash']}.jpg").convert("RGB"))
        p, _, _ = _forward(run, x)
        tri = {}
        for n, pr in zip(run.class_names, p):
            tri[triage_of_type(n)] = tri.get(triage_of_type(n), 0.0) + float(pr)
        pred.append(max(tri, key=tri.get))
    y = np.array([r["three_partition_label"] for r in got])
    pred = np.array(pred)
    fst = np.array([r["fitzpatrick_scale"] for r in got])

    def stats(m):
        mal, ben = m & (y == "malignant"), m & (y == "benign")
        rec = lambda mask, c: round(float((pred[mask] == c).mean()), 3) if mask.sum() else None  # noqa: E731
        return {"n": int(m.sum()), "n_malignant": int(mal.sum()), "n_benign": int(ben.sum()),
                "malignant_recall": rec(mal, "malignant"), "benign_recall": rec(ben, "benign"),
                "malignant_called_indeterminate": rec(mal, "indeterminate"),
                "accuracy_2class": round(float((pred[m] == y[m]).mean()), 3) if m.sum() else None}
    res = {"run": run.run_id, "licence": "CC BY-NC-SA 3.0 (labels)", "rows_selected": len(rows),
           "images_fetched": len(got), "images_unreachable": len(rows) - len(got),
           "all": stats(np.ones(len(y), bool)),
           "by_fitzpatrick": {f"type_{t}": stats(fst == t) for t in "123456"},
           "by_group": {g: stats(np.isin(fst, ts)) for g, ts in GROUPS.items()},
           "caveat": "atlas photos, different domain from PAD; compare across skin types, not with PAD numbers; "
                     "groups with fewer than 30 malignant are indicative only"}
    (ROOT / "results" / "eval" / f"{run.run_id}__fitzpatrick17k.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("images_fetched", "images_unreachable", "all", "by_group")}, indent=1))


if __name__ == "__main__":
    main()
