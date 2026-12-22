"""Make a 'pad_crop' collection: each PAD-UFES-20 photo cropped to the segmenter's lesion box.

    python backend/src/data/make_pad_crops.py --weights C:/.../seg_effb0/best.pt

The segmenter (trained on HAM10000 dermatoscope masks) runs on a 224x224 view of each photo;
the bounding box of the mask, padded by MARGIN of its size, is cut from the full-size photo and
saved as a square. If the mask is missing or implausible (<2% or >80% of the frame) the whole
photo is kept, so every image has a crop. Splits and metadata are copied unchanged, so the
patient-grouped train/val/test assignment is identical. Output data/pad_crop/ stays out of git;
results/eval/pad_crop_stats.json counts how many were cropped.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402

from data.dataset import MEAN, STD  # noqa: E402
from models_seg import SegNet  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
MARGIN = 0.25
LOW, HIGH = 0.02, 0.80


def box_from_mask(m: np.ndarray):
    ys, xs = np.where(m)
    if len(ys) == 0:
        return None
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    a = ap.parse_args()
    src, dst = ROOT / "data" / "pad_ufes_20", ROOT / "data" / "pad_crop"
    (dst / "images").mkdir(parents=True, exist_ok=True)
    for f in ("metadata.json", "splits.json"):
        shutil.copy(src / f, dst / f)
    model = SegNet(pretrained=False)
    model.load_state_dict(torch.load(a.weights, map_location="cpu", weights_only=True))
    model.eval()
    prep = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                               transforms.Normalize(MEAN, STD)])
    stats = {"n": 0, "cropped": 0, "kept_whole": 0}
    for rec in json.loads((src / "metadata.json").read_text()):
        iid = rec["isic_id"]
        f = next((p for e in (".jpg", ".png", ".jpeg") if (p := src / "images" / f"{iid}{e}").exists()), None)
        if f is None:
            continue
        img = Image.open(f).convert("RGB")
        with torch.no_grad():
            m = (model(prep(img)[None])[0, 0] > 0).numpy()
        share, box = m.mean(), box_from_mask(m)
        stats["n"] += 1
        if box is None or not (LOW <= share <= HIGH):
            out = img
            stats["kept_whole"] += 1
        else:
            w, h = img.size
            x0, y0, x1, y1 = box
            sx, sy = w / 224, h / 224
            cx, cy = (x0 + x1) / 2 * sx, (y0 + y1) / 2 * sy
            side = max((x1 - x0) * sx, (y1 - y0) * sy) * (1 + 2 * MARGIN)
            side = max(side, 0.2 * min(w, h))
            l, t = max(0, cx - side / 2), max(0, cy - side / 2)
            r, b = min(w, cx + side / 2), min(h, cy + side / 2)
            out = img.crop((int(l), int(t), int(r), int(b)))
            stats["cropped"] += 1
        out.save(dst / "images" / f"{iid}.jpg", quality=95)
    (ROOT / "results" / "eval" / "pad_crop_stats.json").write_text(json.dumps(stats, indent=1))
    print(stats)


if __name__ == "__main__":
    main()
