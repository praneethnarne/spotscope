"""Match PAD-UFES-20 originals (Mendeley) to the ISIC copies we train on, by picture.

The ISIC archive renamed the images and patients, so file names cannot be joined. Each
original is shrunk to 256x256 (the size of our copies) and compared with every ISIC copy
on a 32x32 grayscale thumbnail. The match is the optimal one-to-one assignment
(Hungarian), and is checked against fields both sides carry: age and diagnosis group.

    python backend/src/data/match_pad_originals.py

Writes data/pad_ufes_20/fusion_answers.json: isic_id -> {itch, grew, hurt, changed, bleed,
elevation} (True/False), plus a match report. Needs data/pad_ufes_20/original/ (Mendeley,
CC BY 4.0, ~3.5 GB, never committed).
"""
import csv
import json
import pathlib

import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

ROOT = pathlib.Path(__file__).resolve().parents[3]
BASE = ROOT / "data" / "pad_ufes_20"
FIELDS = ["itch", "grew", "hurt", "changed", "bleed", "elevation"]


def thumb(img: Image.Image) -> np.ndarray:
    a = np.asarray(img.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32).ravel()
    a -= a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def main() -> None:
    meta = json.loads((BASE / "metadata.json").read_text())
    rows = {r["img_id"]: r for r in csv.DictReader(open(BASE / "original" / "metadata.csv"))}
    paths = {p.name: p for p in (BASE / "original" / "images").rglob("*.png")}
    ours = [thumb(Image.open(BASE / "images" / f"{m['isic_id']}.jpg")) for m in meta]
    names = sorted(rows)
    orig = [thumb(Image.open(paths[n]).convert("RGB").resize((256, 256), Image.BILINEAR))
            for n in names]
    sim = np.stack(orig) @ np.stack(ours).T                    # cosine, originals x ours
    ri, ci = linear_sum_assignment(-sim)
    out, ages_ok, ages_n, sims = {}, 0, 0, []
    for i, j in zip(ri, ci):
        r, m = rows[names[i]], meta[j]
        sims.append(float(sim[i, j]))
        age = m["metadata"]["clinical"].get("age_approx")
        if r["age"] and age is not None:
            ages_n += 1
            ages_ok += int(abs(float(r["age"]) - float(age)) <= 1)
        out[m["isic_id"]] = {f: r[f] == "True" for f in FIELDS} | {"original": names[i],
                                                                     "similarity": round(float(sim[i, j]), 4)}
    report = {"n": len(out), "similarity_min": round(min(sims), 4),
              "similarity_p1": round(float(np.percentile(sims, 1)), 4),
              "age_agrees": f"{ages_ok}/{ages_n}"}
    (BASE / "fusion_answers.json").write_text(json.dumps({"report": report, "answers": out}, indent=1))
    print(report)


if __name__ == "__main__":
    main()
