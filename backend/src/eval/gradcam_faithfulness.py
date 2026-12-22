"""Does the Grad-CAM heatmap point at what the model actually uses? A deletion test.

    python backend/src/eval/gradcam_faithfulness.py --run pad_ft_effb0_phoneaug

For each test image: take the model's predicted lesion type, rank the image's regions by
Grad-CAM, then remove regions in that order and watch the predicted type's probability.
If the heatmap is faithful, removing the "hottest" regions first should drop the
probability faster than removing regions in a random order.

Details that matter for reading the result:
  * The heatmap comes from EfficientNet-B0's last convolutional block, which is a 7x7
    grid at 224 px input. The demo shows it upsampled and smooth, but its real
    resolution is 49 cells of 32x32 px, so regions are ranked and removed per cell.
  * "Removed" means replaced by a heavily blurred copy of the same image (not black):
    black squares are themselves a strong, unnatural signal that a model can react to.
  * The random baseline uses several seeds; its spread is reported.
  * Lower area under the deletion curve (AUC) = probability falls faster = more faithful.
    The paired difference (Grad-CAM minus random, per image) is bootstrapped.

This does NOT check the heatmap against dermatologists' lesion outlines (segmentation
masks); that remains open.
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
import torchvision.transforms.functional as TF  # noqa: E402

from data.dataset import ISICDataset  # noqa: E402
from demo.inference import grad_cam, load_run  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
GRID = 7
CELL = 224 // GRID
STEPS = [0, 1, 2, 3, 5, 8, 12, 18, 25, 35, 49]     # cells removed (of 49)


def cell_scores(cam: np.ndarray) -> np.ndarray:
    """Mean heatmap value per 32x32 cell, flattened to 49."""
    return cam[:GRID * CELL, :GRID * CELL].reshape(GRID, CELL, GRID, CELL).mean(axis=(1, 3)).ravel()


def deletion_batch(x: torch.Tensor, filler: torch.Tensor, order: np.ndarray) -> torch.Tensor:
    """One image per step in STEPS, with the first k cells of `order` replaced."""
    out = []
    for k in STEPS:
        xi = x.clone()
        for cell in order[:k]:
            r, c = divmod(int(cell), GRID)
            sl = (slice(None), slice(r * CELL, (r + 1) * CELL), slice(c * CELL, (c + 1) * CELL))
            xi[sl] = filler[sl]
        out.append(xi)
    return torch.stack(out)


def auc(probs: np.ndarray) -> float:
    """Area under probability-vs-fraction-removed, fraction in [0, 1]."""
    f = np.asarray(STEPS) / (GRID * GRID)
    return float(np.sum((probs[1:] + probs[:-1]) / 2 * np.diff(f)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="pad_ft_effb0_phoneaug")
    ap.add_argument("--collection", default="pad_ufes_20")
    ap.add_argument("--split", default="test")
    ap.add_argument("--random-seeds", type=int, default=5)
    args = ap.parse_args()

    run = load_run(ROOT / "results" / "runs" / args.run)
    ds = ISICDataset(args.collection, args.split, target="lesion_type")
    rng = np.random.default_rng(0)

    cam_curves, rand_curves, cam_aucs, rand_aucs = [], [], [], []
    for i in range(len(ds)):
        x, _ = ds[i]
        with torch.no_grad():
            p0 = torch.softmax(run.model(x[None].to(run.device)), 1)[0]
        c = int(p0.argmax())
        cam = grad_cam(run, x[None], c)
        order = np.argsort(-cell_scores(cam), kind="stable")
        filler = TF.gaussian_blur(x, kernel_size=[51, 51], sigma=[20.0, 20.0])

        orders = [order] + [rng.permutation(GRID * GRID) for _ in range(args.random_seeds)]
        batch = torch.cat([deletion_batch(x, filler, o) for o in orders]).to(run.device)
        with torch.no_grad():
            probs = torch.softmax(run.model(batch), 1)[:, c].cpu().numpy()
        probs = probs.reshape(len(orders), len(STEPS))
        cam_curves.append(probs[0])
        rand_curves.append(probs[1:].mean(0))
        cam_aucs.append(auc(probs[0]))
        rand_aucs.append(np.mean([auc(p) for p in probs[1:]]))
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(ds)}", flush=True)

    cam_aucs, rand_aucs = np.asarray(cam_aucs), np.asarray(rand_aucs)
    diff = cam_aucs - rand_aucs
    boot = np.random.default_rng(1).integers(0, len(diff), (2000, len(diff)))
    lo, hi = np.percentile(diff[boot].mean(1), [2.5, 97.5])

    out = {
        "meta": {"run": args.run, "collection": args.collection, "split": args.split,
                 "n": int(len(diff)), "grid": f"{GRID}x{GRID}", "steps_cells_removed": STEPS,
                 "fill": "gaussian blur, kernel 51, sigma 20 (normalised input space)",
                 "random_seeds": args.random_seeds,
                 "target": "predicted lesion type's softmax probability (uncalibrated)"},
        "deletion_auc": {"gradcam_mean": round(float(cam_aucs.mean()), 4),
                         "random_mean": round(float(rand_aucs.mean()), 4),
                         "paired_diff_mean": round(float(diff.mean()), 4),
                         "paired_diff_ci95": [round(float(lo), 4), round(float(hi), 4)],
                         "share_images_gradcam_lower": round(float((diff < 0).mean()), 4)},
        "mean_curve": {"gradcam": [round(float(v), 4) for v in np.mean(cam_curves, 0)],
                       "random": [round(float(v), 4) for v in np.mean(rand_curves, 0)]},
    }
    dest = ROOT / "results" / "eval" / f"{args.run}__{args.collection}_{args.split}__gradcam_deletion.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["deletion_auc"], indent=2))
    print(f"wrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
