"""Does the deployed model's Grad-CAM sit on the lesion in phone photos? Proxy check on PAD-UFES-20.

    python backend/src/eval/gradcam_vs_seg_pad.py --run-dir C:/.../pad_ft_effb0_phoneaug \
        --seg-weights C:/.../seg_effb0/best.pt

PAD-UFES-20 has no lesion outlines, so the reference here is the HAM10000-trained lesion
segmenter's mask on the same photo. That is a proxy, not ground truth: it is wrong on
photos with no clear spot (see seg_on_pad), so images where the mask is nearly empty (<2%)
or nearly the whole frame (>80%) are excluded and counted. Metrics follow
gradcam_vs_mask.py: Grad-CAM energy inside the mask minus the mask's area share (0 = no
better than spreading evenly), IoU of the half-peak heat with the mask, pointing game.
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

from data.dataset import ISICDataset  # noqa: E402
from demo.inference import grad_cam, load_run  # noqa: E402
from eval.gradcam_vs_mask import ci  # noqa: E402
from models_seg import SegNet  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--seg-weights", required=True)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    run = load_run(pathlib.Path(a.run_dir))
    seg = SegNet(pretrained=False)
    seg.load_state_dict(torch.load(a.seg_weights, map_location="cpu"))
    seg.eval()
    ds = ISICDataset("pad_ufes_20", a.split, target="lesion_type")
    energy, area, iou, point, skipped = [], [], [], [], 0
    for i in range(len(ds)):
        x, _ = ds[i]
        with torch.no_grad():
            mask = (seg(x[None])[0, 0] > 0).numpy()
            p = torch.softmax(run.model(x[None].to(run.device)), 1)[0]
        share = float(mask.mean())
        if share < 0.02 or share > 0.8:
            skipped += 1
            continue
        cam = grad_cam(run, x[None], int(p.argmax()))
        if cam.sum() <= 0 or cam.shape != mask.shape:
            from PIL import Image
            if cam.sum() <= 0:
                skipped += 1
                continue
            cam = np.asarray(Image.fromarray(cam.astype("float32")).resize(mask.shape[::-1]))
        energy.append(float(cam[mask].sum() / cam.sum()))
        area.append(share)
        hot = cam >= 0.5 * cam.max()
        iou.append(float((hot & mask).sum() / max((hot | mask).sum(), 1)))
        point.append(bool(mask.flat[int(cam.argmax())]))
    energy, area, iou = map(np.asarray, (energy, area, iou))
    gain = energy - area
    out = {"meta": {"run": pathlib.Path(a.run_dir).name, "split": a.split, "n_used": int(len(energy)),
                    "n_skipped_mask_empty_or_whole_frame": skipped,
                    "reference": "HAM10000-trained segmenter masks (proxy, not ground truth)"},
           "energy_in_mask": {"mean": round(float(energy.mean()), 4), "ci95": ci(energy)},
           "mask_area_share": {"mean": round(float(area.mean()), 4)},
           "energy_minus_area": {"mean": round(float(gain.mean()), 4), "ci95": ci(gain),
                                 "share_images_above_area": round(float((gain > 0).mean()), 4)},
           "iou_half_peak": {"mean": round(float(iou.mean()), 4), "ci95": ci(iou)},
           "pointing_game": round(float(np.mean(point)), 4)}
    dest = ROOT / "results" / "eval" / f"{out['meta']['run']}__pad_ufes_20_{a.split}__gradcam_vs_seg.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
