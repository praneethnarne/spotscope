"""How often does the 'unfamiliar image' check catch pictures that are not skin lesions?

    python backend/src/eval/nonlesion_catch.py --run-dir C:/.../results/runs/pad_ft_effb0_phoneaug \
        --dtd-dir data/dtd/x/dtd/images --n 600

Non-lesion set: Describable Textures Dataset (research-use licence, kept out of git), random sample.
Control: real PAD-UFES-20 test photos, to show what fraction of true lesions the same rules flag.
Reported per set: raw OOD flag, the gated rule used by the demo (OOD and top class < 50%),
abstained (gated flag or triage confidence under the calibrated threshold), and answered.
Textures are only a proxy: they are not photos of skin, objects or faces.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401,E402

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from demo.inference import _forward, load_run, preprocess  # noqa: E402
from data.labels import triage_of_type  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]


def rates(run, images):
    flags = {"raw_ood": 0, "gated_unfamiliar": 0, "abstained": 0, "answered": 0}
    for img in images:
        x, _ = preprocess(img.convert("RGB"))
        p, ood_hit, _ = _forward(run, x)
        tri: dict[str, float] = {}
        for name, pr in zip(run.class_names, p):
            tri[triage_of_type(name)] = tri.get(triage_of_type(name), 0.0) + float(pr)
        gated = ood_hit and float(p.max()) < 0.5
        abst = gated or max(tri.values()) < (run.threshold or 0.5)
        flags["raw_ood"] += int(ood_hit)
        flags["gated_unfamiliar"] += int(gated)
        flags["abstained"] += int(abst)
        flags["answered"] += int(not abst)
    n = len(images)
    return {"n": n, **{k: round(v / n, 3) for k, v in flags.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--dtd-dir", required=True)
    ap.add_argument("--n", type=int, default=600)
    a = ap.parse_args()
    run = load_run(a.run_dir)
    rng = random.Random(0)
    files = sorted(pathlib.Path(a.dtd_dir).glob("*/*.jpg"))
    dtd = [Image.open(f) for f in rng.sample(files, min(a.n, len(files)))]
    splits = json.loads((ROOT / "data" / "pad_ufes_20" / "splits.json").read_text())["assignment"]
    ids = sorted(k for k, v in splits.items() if v == "test")
    img_dir = ROOT / "data" / "pad_ufes_20" / "images"
    pad = []
    for i in ids:
        for ext in (".jpg", ".png", ".jpeg"):
            f = img_dir / f"{i}{ext}"
            if f.exists():
                pad.append(Image.open(f))
                break
    res = {"run": run.run_id, "threshold": run.threshold,
           "dtd_textures": rates(run, dtd), "pad_test_lesions_control": rates(run, pad),
           "note": "Textures are a proxy for non-skin images only; see docstring."}
    (ROOT / "results" / "eval" / f"{run.run_id}__nonlesion_catch.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
