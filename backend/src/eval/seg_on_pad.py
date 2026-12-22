"""Run the lesion segmenter (trained on HAM10000 dermatoscope masks) on PAD-UFES-20 phone photos.

PAD-UFES-20 has no lesion masks, so this cannot score the outlines. It reports what can be
checked without them: the mask-area distribution, how often the mask is empty, nearly the
whole frame, or touches the border, plus a figure grid for a visual check.

    python backend/src/eval/seg_on_pad.py --weights C:/path/seg_effb0/best.pt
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

from data.dataset import ISICDataset  # noqa: E402
from models_seg import SegNet  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT / "results" / "runs" / "seg_effb0" / "best.pt"))
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    model = SegNet(pretrained=False)
    model.load_state_dict(torch.load(a.weights, map_location="cpu"))
    model.eval()
    ds = ISICDataset("pad_ufes_20", a.split, target="triage")
    imgs, masks = [], []
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch_size=32, shuffle=False, num_workers=0):
            masks.append((model(x)[:, 0] > 0).numpy())
            imgs.append(x.numpy())
    M = np.concatenate(masks)
    X = np.concatenate(imgs)
    area = M.mean((1, 2))
    border = M[:, 0].any(1) | M[:, -1].any(1) | M[:, :, 0].any(1) | M[:, :, -1].any(1)
    q = np.quantile(area, [0.05, 0.25, 0.5, 0.75, 0.95])
    res = {"split": a.split, "n": int(len(M)),
           "mask_area_share_quantiles": dict(zip(["p05", "p25", "p50", "p75", "p95"], map(lambda v: round(float(v), 4), q))),
           "share_empty_mask(<0.5%)": round(float((area < 0.005).mean()), 3),
           "share_nearly_whole_frame(>80%)": round(float((area > 0.8).mean()), 3),
           "share_touching_border": round(float(border.mean()), 3),
           "note": "No PAD masks exist; outline quality is judged from results/figures/seg_on_pad_grid.png only."}
    (ROOT / "results" / "eval" / "seg_effb0__pad_ufes_20_test__mask_stats.json").write_text(json.dumps(res, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(0)
    idx = rng.choice(len(M), 24, replace=False)
    fig, axs = plt.subplots(4, 6, figsize=(12, 8.2))
    for ax, i in zip(axs.ravel(), idx):
        img = np.clip(X[i].transpose(1, 2, 0) * STD + MEAN, 0, 1)
        ax.imshow(img)
        ax.contour(M[i], levels=[0.5], colors="lime", linewidths=1.2)
        ax.set_title(f"area {area[i]:.0%}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    (ROOT / "results" / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "results" / "figures" / "seg_on_pad_grid.png", dpi=110)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
