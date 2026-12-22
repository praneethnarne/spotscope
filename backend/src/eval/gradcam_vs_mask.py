"""Does the Grad-CAM heatmap sit on the lesion? Compared with HAM10000's own lesion masks.

    python backend/src/eval/gradcam_vs_mask.py --run ham_effb0_colab

Masks: data/ham10000/segmentations/ (expert lesion outlines, CC BY-NC 4.0; see
docs/DATASET_CARD.md). Mask and image get the same test-time transform (resize, centre crop).

Per test image, for the model's predicted lesion type:
  * energy in mask  = sum(heatmap inside mask) / sum(heatmap). A heatmap spread evenly gives
    exactly the mask's area share, so the baseline for each image is its mask area share and
    the number that matters is the paired gain (energy - area share).
  * IoU of the heatmap thresholded at 0.5 of its peak with the mask.
  * pointing game: is the hottest pixel inside the mask?
Sanity test (target-class sensitivity): the same image explained for its top-ranked class and
for its second-ranked class. If the heatmap does not react to the class at all, the two maps
are almost identical; reported as the mean Pearson correlation and the share of images whose
two maps correlate above 0.95.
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
from torchvision import transforms  # noqa: E402

from data.dataset import IMAGE_SIZE, ISICDataset  # noqa: E402
from demo.inference import grad_cam, load_run  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]


def load_mask(isic_id: str, size: int = IMAGE_SIZE) -> np.ndarray | None:
    path = ROOT / "data" / "ham10000" / "segmentations" / f"{isic_id}_segmentation.png"
    if not path.exists():
        return None
    m = Image.open(path).convert("L")
    tf = transforms.Compose([transforms.Resize(int(size * 1.14), transforms.InterpolationMode.NEAREST),
                             transforms.CenterCrop(size)])
    return np.asarray(tf(m)) > 127


def ci(v: np.ndarray, seed: int = 1) -> list[float]:
    boot = np.random.default_rng(seed).integers(0, len(v), (2000, len(v)))
    lo, hi = np.percentile(v[boot].mean(1), [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="ham_effb0_colab")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    run = load_run(ROOT / "results" / "runs" / args.run)
    ds = ISICDataset("ham10000", args.split, target="lesion_type")
    energy, area, iou, point, corr = [], [], [], [], []
    for i in range(len(ds)):
        mask = load_mask(ds.records[i]["isic_id"])
        if mask is None or mask.sum() == 0:
            continue
        x, _ = ds[i]
        with torch.no_grad():
            p = torch.softmax(run.model(x[None].to(run.device)), 1)[0]
        order = torch.argsort(p, descending=True)
        cam = grad_cam(run, x[None], int(order[0]))
        cam2 = grad_cam(run, x[None], int(order[1]))
        tot = cam.sum()
        if tot <= 0:
            continue
        energy.append(float(cam[mask].sum() / tot))
        area.append(float(mask.mean()))
        hot = cam >= 0.5 * cam.max()
        iou.append(float((hot & mask).sum() / max((hot | mask).sum(), 1)))
        point.append(bool(mask.flat[int(cam.argmax())]))
        a, b = cam.ravel(), cam2.ravel()
        corr.append(float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else 1.0)
        if len(energy) % 100 == 0:
            print(len(energy), flush=True)
        if args.limit and len(energy) >= args.limit:
            break

    energy, area, iou = map(np.asarray, (energy, area, iou))
    gain = energy - area
    corr = np.asarray(corr)
    out = {
        "meta": {"run": args.run, "split": args.split, "n": int(len(energy)),
                 "masks": "HAM10000 own lesion masks (Tschandl), resize+centre-crop like the model input",
                 "target": "predicted lesion type; sensitivity check uses 2nd-ranked type"},
        "energy_in_mask": {"mean": round(float(energy.mean()), 4), "ci95": ci(energy)},
        "mask_area_share": {"mean": round(float(area.mean()), 4)},
        "energy_minus_area": {"mean": round(float(gain.mean()), 4), "ci95": ci(gain),
                              "share_images_above_area": round(float((gain > 0).mean()), 4)},
        "iou_half_peak": {"mean": round(float(iou.mean()), 4), "median": round(float(np.median(iou)), 4),
                          "ci95": ci(iou)},
        "pointing_game": round(float(np.mean(point)), 4),
        "class_sensitivity": {"mean_corr_top_vs_second": round(float(corr.mean()), 4),
                              "share_corr_above_0.95": round(float((corr > 0.95).mean()), 4)},
    }
    dest = ROOT / "results" / "eval" / f"{args.run}__ham10000_{args.split}__gradcam_vs_mask.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    print(f"wrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
