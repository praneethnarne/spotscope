"""Train and evaluate the lesion segmentation model.

    python backend/src/train/train_seg.py --run-name seg_effb0 --epochs 8 --workers 0

Loss: BCE + soft Dice. Selection on validation Dice. Reports test Dice and IoU (per-image mean,
with a bootstrap 95% CI) to results/eval/<run>__ham10000_test__seg.json.
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401,E402
from data.dataset import ROOT  # noqa: E402
from data.seg_dataset import SegDataset  # noqa: E402
from models_seg import SegNet, dice_iou  # noqa: E402
from train.train import pick_device, set_seed  # noqa: E402


def soft_dice_loss(logits, y, eps=1e-6):
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    return (1 - (2 * inter + eps) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps)).mean()


@torch.no_grad()
def scores(model, loader, device):
    model.eval()
    d, j = [], []
    for x, y in loader:
        a, b = dice_iou(model(x.to(device)), y.to(device))
        d += a.cpu().tolist(); j += b.cpu().tolist()
    return np.asarray(d), np.asarray(j)


def ci(v, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    m = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-name", default="seg_effb0")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init-from", default="results/runs/ham_effb0_colab/best.pt",
                    help="classification checkpoint whose backbone initialises the encoder ('' = ImageNet)")
    args = ap.parse_args()
    set_seed(args.seed)
    device = pick_device()
    run_dir = ROOT / "results" / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    tr, va, te = SegDataset("train"), SegDataset("val"), SegDataset("test")
    mk = lambda ds, sh: DataLoader(ds, batch_size=args.batch_size, shuffle=sh, num_workers=args.workers)  # noqa: E731
    ltr, lva, lte = mk(tr, True), mk(va, False), mk(te, False)
    model = SegNet()
    if args.init_from:
        model.load_backbone(torch.load(ROOT / args.init_from, map_location="cpu"))
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    bce = torch.nn.BCEWithLogitsLoss()
    config = {**vars(args), "n_train": len(tr), "n_val": len(va), "n_test": len(te), "device": str(device),
              "masks": "HAM10000_segmentations_lesion_tschandl (Harvard Dataverse DBW86T, CC BY-NC 4.0)"}
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"train {len(tr)} val {len(va)} test {len(te)} on {device}", flush=True)

    best, history = -1.0, []
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); tot = n = 0
        for x, y in ltr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = bce(out, y) + soft_dice_loss(out, y)
            loss.backward(); opt.step()
            tot += loss.item() * x.size(0); n += x.size(0)
        sched.step()
        d, j = scores(model, lva, device)
        history.append({"epoch": ep, "train_loss": tot / n, "val_dice": float(d.mean()), "val_iou": float(j.mean()),
                        "seconds": round(time.time() - t0, 1)})
        print(f"epoch {ep}/{args.epochs} loss {tot/n:.4f} val_dice {d.mean():.4f} val_iou {j.mean():.4f} "
              f"({history[-1]['seconds']:.0f}s)", flush=True)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        if d.mean() > best:
            best = float(d.mean()); torch.save(model.state_dict(), run_dir / "best.pt")

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu")); model.to(device)
    d, j = scores(model, lte, device)
    out = {"run": args.run_name, "split": "test", "n": int(len(d)), "best_val_dice": round(best, 4),
           "dice": {"mean": round(float(d.mean()), 4), "median": round(float(np.median(d)), 4), "ci95": ci(d)},
           "iou": {"mean": round(float(j.mean()), 4), "median": round(float(np.median(j)), 4), "ci95": ci(j)},
           "share_dice_below_0.5": round(float((d < 0.5).mean()), 4)}
    (ROOT / "results" / "eval" / f"{args.run_name}__ham10000_test__seg.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
