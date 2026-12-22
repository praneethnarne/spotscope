"""How well does the model hold up on worse photos? Controlled, seeded image damage.

    python backend/src/eval/robustness.py --runs pad_ft_effb0_phoneaug pad_ft_effb0

Each test image is damaged in one way at three fixed severities, then evaluated at the
triage level. Damage is deterministic (seeded per image), so every model sees exactly
the same damaged images and the comparison between models is paired.

Two families, kept apart on purpose:
  * IN_TRAINING -- the effects PhoneCapture (dataset.py) simulates during training with
    --phone-aug: colour cast, blur, low resolution, JPEG. Severity 3 goes beyond the
    training range. Doing well here partly just shows the augmentation was learned.
  * NOT_IN_TRAINING -- effects outside PhoneCapture: dim light, over-exposure, sensor
    noise, rotation, and the spot taken from further away. Note that BOTH runs were
    trained with flips, +-20 degree rotation and +-15% brightness/contrast jitter
    (build_transforms), so rotation and mild light changes are partly familiar to both;
    the severities here go well past those ranges.

The no-augmentation run (pad_ft_effb0) is the control. The paired bootstrap on
accuracy differences (same images, same damage) is what can say whether phone
augmentation helps under damage -- on clean test images the two runs' intervals overlap.
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401,E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageFilter  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from data import labels  # noqa: E402
from data.dataset import ISICDataset  # noqa: E402
from eval.evaluate import collapse_logits_to_triage, collect_predictions  # noqa: E402
from train import metrics  # noqa: E402
from train.train import build_model, pick_device  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
SEED = 1234


# ---- damage functions: (img, severity 1..3, rng) -> img -------------------------------

def colour_cast(img, s, rng):
    amp = {1: 0.10, 2: 0.20, 3: 0.30}[s]           # training: up to +-0.15
    gains = 1 + rng.uniform(-amp, amp, 3)
    arr = np.asarray(img, dtype=np.float32) * gains.astype(np.float32)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def blur(img, s, rng):
    return img.filter(ImageFilter.GaussianBlur({1: 1.0, 2: 2.0, 3: 3.5}[s]))  # training: <= 1.8


def low_resolution(img, s, rng):
    f = {1: 0.6, 2: 0.35, 3: 0.2}[s]                # training: >= 0.3
    w, h = img.size
    small = img.resize((max(1, int(w * f)), max(1, int(h * f))), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


def jpeg(img, s, rng):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality={1: 60, 2: 30, 3: 10}[s])  # training: >= 30
    buf.seek(0)
    with Image.open(buf) as j:
        return j.convert("RGB")


def dim_light(img, s, rng):
    k = {1: 0.75, 2: 0.55, 3: 0.35}[s]
    arr = np.asarray(img, dtype=np.float32) * k
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def over_exposure(img, s, rng):
    k = {1: 1.25, 2: 1.5, 3: 1.8}[s]
    arr = np.asarray(img, dtype=np.float32) * k
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def sensor_noise(img, s, rng):
    sigma = {1: 8, 2: 16, 3: 30}[s]
    arr = np.asarray(img, dtype=np.float32) + rng.normal(0, sigma, (img.size[1], img.size[0], 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def rotation(img, s, rng):
    deg = {1: 15, 2: 45, 3: 90}[s]
    mean = tuple(int(v) for v in np.asarray(img).reshape(-1, 3).mean(0))
    return img.rotate(deg, resample=Image.BILINEAR, fillcolor=mean)


def further_away(img, s, rng):
    """The spot fills less of the frame: shrink and pad with reflected skin."""
    k = {1: 0.8, 2: 0.6, 3: 0.45}[s]
    w, h = img.size
    small = np.asarray(img.resize((max(1, int(w * k)), max(1, int(h * k))), Image.BILINEAR))
    pad_y, pad_x = h - small.shape[0], w - small.shape[1]
    arr = np.pad(small, ((pad_y // 2, pad_y - pad_y // 2), (pad_x // 2, pad_x - pad_x // 2), (0, 0)),
                 mode="reflect")
    return Image.fromarray(arr)


IN_TRAINING = {"colour_cast": colour_cast, "blur": blur, "low_resolution": low_resolution,
               "jpeg": jpeg}
NOT_IN_TRAINING = {"dim_light": dim_light, "over_exposure": over_exposure,
                   "sensor_noise": sensor_noise, "rotation": rotation,
                   "further_away": further_away}
DAMAGE = {**IN_TRAINING, **NOT_IN_TRAINING}


class Damaged(Dataset):
    """An ISICDataset split with one damage applied before the usual eval transform."""

    def __init__(self, base: ISICDataset, fn=None, severity: int = 0):
        self.base, self.fn, self.severity = base, fn, severity

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        record = self.base.records[i]
        with Image.open(self.base.images / f"{record['isic_id']}.jpg") as img:
            img = img.convert("RGB")
            if self.fn is not None:
                rng = np.random.default_rng([SEED, i, self.severity])
                img = self.fn(img, self.severity, rng)
            x = self.base.transform(img)
        return x, self.base.class_to_idx[self.base.label_of(record)]


def summarise(y, p):
    rep = metrics.report(y, p, list(labels.TRIAGE))
    return {"accuracy": round(rep["accuracy"], 4), "macro_f1": round(rep["macro_f1"], 4),
            "malignant_recall": round(rep["per_class"]["malignant"]["recall"], 4)}


def paired_diff_ci(y, pa, pb, n=2000, seed=0):
    """95% bootstrap CI of accuracy(a) - accuracy(b) on the same images."""
    rng = np.random.default_rng(seed)
    ca, cb = (pa == y).astype(float), (pb == y).astype(float)
    idx = rng.integers(0, len(y), (n, len(y)))
    d = ca[idx].mean(1) - cb[idx].mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": round(float(ca.mean() - cb.mean()), 4), "ci": [round(float(lo), 4), round(float(hi), 4)],
            **mcnemar(y, pa, pb)}


def mcnemar(y, pa, pb):
    """Exact two-sided McNemar test on the images exactly one of the two models gets right."""
    from math import comb
    b = int(((pa == y) & (pb != y)).sum())
    c = int(((pa != y) & (pb == y)).sum())
    n, k = b + c, min(b, c)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"only_first_right": b, "only_other_right": c, "mcnemar_p": round(p, 4)}


def load(run, device):
    run_dir = ROOT / "results" / "runs" / run
    config = json.loads((run_dir / "config.json").read_text())
    model, _ = build_model(config["arch"], len(config["class_names"]))
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location="cpu"))
    return model.to(device).eval(), config["class_names"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=["pad_ft_effb0_phoneaug", "pad_ft_effb0"],
                    help="first run is compared against each of the others, paired")
    ap.add_argument("--collection", default="pad_ufes_20")
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    args = ap.parse_args()

    device = pick_device()
    base = ISICDataset(args.collection, args.split, target="triage")
    conditions = [("clean", None, 0)] + [(n, f, s) for n, f in DAMAGE.items() for s in (1, 2, 3)]

    preds: dict[str, dict[str, np.ndarray]] = {}
    y_true = None
    for run in args.runs:
        model, classes = load(run, device)
        preds[run] = {}
        for name, fn, sev in conditions:
            loader = DataLoader(Damaged(base, fn, sev), batch_size=64, shuffle=False,
                                num_workers=args.workers)
            logits, y = collect_predictions(model, loader, device)
            preds[run][f"{name}@{sev}"] = collapse_logits_to_triage(logits, classes).argmax(1)
            y_true = y
            print(f"{run:24} {name}@{sev}  acc {(preds[run][f'{name}@{sev}'] == y).mean():.3f}",
                  flush=True)

    out = {"meta": {"runs": args.runs, "collection": args.collection, "split": args.split,
                    "n": int(len(y_true)), "seed": SEED,
                    "in_training": list(IN_TRAINING), "not_in_training": list(NOT_IN_TRAINING)},
           "results": {}, "paired_vs_first": {}}
    first = args.runs[0]
    for run in args.runs:
        out["results"][run] = {k: summarise(y_true, p) for k, p in preds[run].items()}
    for other in args.runs[1:]:
        out["paired_vs_first"][other] = {
            k: paired_diff_ci(y_true, preds[first][k], preds[other][k]) for k in preds[first]}

    dest = ROOT / "results" / "eval" / f"robustness__{args.collection}_{args.split}{args.tag}.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nwrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
