"""Two-stage fine-tuning for the SpotScope baseline.

    python backend/src/train/train.py --collection ham10000 --target lesion_type

Stage 1 trains only the classifier head with the backbone frozen. Stage 2
unfreezes the backbone and continues at a much lower learning rate. The second
stage is the point: the codebase this project replaced froze its backbone and
never unfroze it, which is why it plateaued around 0.69 accuracy. Feature
extraction alone leaves most of the available performance on the table.

Every run writes its config, per-epoch history and best checkpoint under
results/runs/<run_id>/, so any reported number can be traced back to the exact
settings that produced it.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import bootstrap  # noqa: F401,E402  (sets SSL_CERT_FILE before torch.hub runs)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from torchvision import models  # noqa: E402

from data.dataset import ISICDataset  # noqa: E402
from train import metrics  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]

ARCHS = {
    "efficientnet_b0": (models.efficientnet_b0,
                        models.EfficientNet_B0_Weights.IMAGENET1K_V1),
    "efficientnet_b2": (models.efficientnet_b2,
                        models.EfficientNet_B2_Weights.IMAGENET1K_V1),
    "efficientnet_b3": (models.efficientnet_b3,
                        models.EfficientNet_B3_Weights.IMAGENET1K_V1),
    "mobilenet_v3_small": (models.mobilenet_v3_small,
                           models.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
}


def _to_device(x, device):
    """Images, or (image, answers) for fusion models."""
    if isinstance(x, (list, tuple)):
        return type(x)(t.to(device, non_blocking=True) for t in x)
    return x.to(device, non_blocking=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.mps.manual_seed(seed) if torch.backends.mps.is_available() else None


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_model(arch: str, n_classes: int):
    builder, weights = ARCHS[arch]
    model = builder(weights=weights)
    if arch.startswith("efficientnet"):
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = torch.nn.Linear(in_f, n_classes)
        head = model.classifier
    elif arch.startswith("mobilenet"):
        in_f = model.classifier[-1].in_features
        model.classifier[-1] = torch.nn.Linear(in_f, n_classes)
        head = model.classifier
    else:
        in_f = model.fc.in_features
        model.fc = torch.nn.Linear(in_f, n_classes)
        head = model.fc
    return model, head


def set_backbone_trainable(model, head, trainable: bool) -> None:
    head_params = {id(p) for p in head.parameters()}
    for p in model.parameters():
        if id(p) not in head_params:
            p.requires_grad = trainable


@torch.no_grad()
def evaluate(model, loader, device, class_names):
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        logits = model(_to_device(x, device))
        y_pred.extend(logits.argmax(1).cpu().tolist())
        y_true.extend(y.tolist())
    return metrics.report(y_true, y_pred, class_names)


def save_checkpoint(path, *, model, opt, sched, stage, epoch, history, best):
    """Everything needed to continue exactly where we stopped.

    Written after every epoch, not just at the end, because this trains on a
    laptop that is also used for other work. Without optimizer and scheduler
    state a resume silently restarts the learning-rate schedule, which is a
    different run wearing the same name.
    """
    torch.save({
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "stage": stage,
        "epoch": epoch,
        "history": history,
        "best": best,
    }, path)


class BenignSubsetSampler(torch.utils.data.Sampler):
    """Each epoch: every non-benign training image plus `n_benign` random benign ones.

    For ISIC 2024 (malignant ~0.1%), where a full epoch of 400k small crops is impractical.
    The benign draw differs every epoch (seeded by seed+epoch), so over epochs the model sees
    most benign images; the full-data class counts still drive --weighting.
    """

    def __init__(self, targets, benign_idx, n_benign, seed):
        t = list(targets)
        self.rest = [i for i, y in enumerate(t) if y != benign_idx]
        self.benign = [i for i, y in enumerate(t) if y == benign_idx]
        self.n_benign = min(n_benign, len(self.benign))
        self.seed, self.epoch = seed, 0

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        self.epoch += 1
        pick = torch.randperm(len(self.benign), generator=g)[: self.n_benign].tolist()
        idx = self.rest + [self.benign[i] for i in pick]
        for j in torch.randperm(len(idx), generator=g).tolist():
            yield idx[j]

    def __len__(self):
        return len(self.rest) + self.n_benign


class DistillLoss:
    """(1-a)*CE(student, labels) + a*T^2*KL(teacher_T || student_T). Teacher is frozen."""
    needs_input = True

    def __init__(self, ce, teacher, alpha, temp):
        self.ce, self.teacher, self.alpha, self.temp = ce, teacher, alpha, temp

    def __call__(self, out, y, x):
        with torch.no_grad():
            t = self.teacher(x)
        kd = torch.nn.functional.kl_div(torch.log_softmax(out / self.temp, 1),
                                        torch.softmax(t / self.temp, 1), reduction="batchmean")
        return (1 - self.alpha) * self.ce(out, y) + self.alpha * self.temp ** 2 * kd


def run_epochs(model, head, loaders, device, class_names, *, epochs, lr,
               weight_decay, loss_fn, stage, history, best, run_dir, patience,
               resume_state=None):
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    train_loader, val_loader = loaders
    since_improved = 0
    start_epoch = 1

    if resume_state and resume_state["stage"] == stage:
        opt.load_state_dict(resume_state["optimizer"])
        sched.load_state_dict(resume_state["scheduler"])
        start_epoch = resume_state["epoch"] + 1
        if start_epoch > epochs:
            print(f"  [{stage}] already complete, skipping")
            return
        print(f"  [{stage}] resuming at epoch {start_epoch}")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        started = time.time()
        total_loss, seen = 0.0, 0
        for x, y in train_loader:
            x = _to_device(x, device)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = loss_fn(out, y, x) if getattr(loss_fn, "needs_input", False) else loss_fn(out, y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * y.size(0)
            seen += y.size(0)
        sched.step()

        val = evaluate(model, val_loader, device, class_names)
        record = {
            "stage": stage,
            "epoch": epoch,
            "lr": sched.get_last_lr()[0],
            "train_loss": total_loss / max(seen, 1),
            "val_accuracy": val["accuracy"],
            "val_macro_f1": val["macro_f1"],
            "val_macro_recall": val["macro_recall"],
            "seconds": round(time.time() - started, 1),
        }
        history.append(record)
        print(f"  [{stage}] epoch {epoch:2d}/{epochs}  "
              f"loss {record['train_loss']:.4f}  "
              f"val_acc {val['accuracy']:.4f}  "
              f"val_macroF1 {val['macro_f1']:.4f}  "
              f"({record['seconds']:.0f}s)", flush=True)

        # Selection is on macro F1, not accuracy: with these class balances a
        # model that ignores the rare classes can still look accurate.
        if val["macro_f1"] > best["macro_f1"]:
            best.update({"macro_f1": val["macro_f1"], "stage": stage,
                         "epoch": epoch, "report": val})
            torch.save(model.state_dict(), run_dir / "best.pt")
            since_improved = 0
        else:
            since_improved += 1

        save_checkpoint(run_dir / "last.pt", model=model, opt=opt, sched=sched,
                        stage=stage, epoch=epoch, history=history, best=best)
        (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")

        if patience and since_improved >= patience:
            print(f"  [{stage}] no improvement for {patience} epochs, stopping")
            break


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collection", default="ham10000",
                    help="one collection, or several joined with + for joint training")
    ap.add_argument("--target", default="lesion_type", choices=["triage", "lesion_type", "group", "level2"],
                    help="group = Level 1 (spot/growth, rash, infection, bite/sting, wound/scar) "
                         "on PAD-UFES-20 + SCIN phone photos; --collection is then ignored")
    ap.add_argument("--level2-group", default=None,
                    help="with --target level2: the Level 1 group whose SCIN conditions to classify")
    ap.add_argument("--arch", default="efficientnet_b0", choices=sorted(ARCHS))
    ap.add_argument("--epochs-head", type=int, default=5)
    ap.add_argument("--epochs-full", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--lr-full", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--weighting", default="balanced", choices=["balanced", "sqrt", "none"])
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--benign-per-epoch", type=int, default=None,
                    help="triage runs: each epoch uses all non-benign images plus this many random benign ones")
    ap.add_argument("--distill-from", default=None,
                    help="best.pt of a teacher with the same classes; adds a distillation loss")
    ap.add_argument("--distill-arch", default="efficientnet_b0")
    ap.add_argument("--distill-alpha", type=float, default=0.5)
    ap.add_argument("--distill-temp", type=float, default=2.0)
    ap.add_argument("--image-size", type=int, default=224,
                    help="square input size for lesion-type/triage runs; saved in config.json and "
                         "read back by evaluate/calibrate/ood")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--init-from", default=None,
                    help="checkpoint to start from, for the fine-tune phase")
    ap.add_argument("--source-weights", default=None,
                    help="joint runs: relative sampling weight per collection, e.g. "
                         "pad_ufes_20=4,ham10000=1 (sampled with replacement)")
    ap.add_argument("--phone-aug", action="store_true",
                    help="simulate phone capture (colour cast, blur, low resolution, JPEG) in training")
    ap.add_argument("--fusion", action="store_true",
                    help="PAD-UFES-20 only: add the patient's six yes/no answers "
                         "(data/pad_ufes_20/fusion_answers.json) to the image model")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run from its last.pt, restoring "
                         "optimizer and scheduler state so the schedule is unbroken")
    args = ap.parse_args()

    set_seed(args.seed)
    device = pick_device()

    if args.fusion:
        if args.collection != "pad_ufes_20" or args.target != "lesion_type":
            raise SystemExit("--fusion needs --collection pad_ufes_20 --target lesion_type")
        from data.fusion import FusionDataset
        train_ds = FusionDataset("train", phone_aug=args.phone_aug)
        val_ds = FusionDataset("val")
    elif args.target == "group":
        from data.group_dataset import GroupDataset
        args.collection = "groups"
        train_ds = GroupDataset("train", phone_aug=args.phone_aug)
        val_ds = GroupDataset("val")
    elif args.target == "level2":
        from data.level2_dataset import Level2Dataset
        if not args.level2_group:
            raise SystemExit("--target level2 needs --level2-group")
        args.collection = f"level2_{args.level2_group}"
        train_ds = Level2Dataset(args.level2_group, "train", phone_aug=args.phone_aug)
        val_ds = Level2Dataset(args.level2_group, "val")
    elif "+" in args.collection:
        # joint training, e.g. --collection ham10000+pad_ufes_20
        from data.dataset import JointDataset
        parts = args.collection.split("+")
        train_ds = JointDataset(parts, "train", target=args.target, phone_aug=args.phone_aug)
        val_ds = JointDataset(parts, "val", target=args.target)
    else:
        train_ds = ISICDataset(args.collection, "train", target=args.target,
                               phone_aug=args.phone_aug, image_size=args.image_size)
        val_ds = ISICDataset(args.collection, "val", target=args.target, image_size=args.image_size)
    class_names = list(train_ds.classes)

    run_id = args.run_name or (f"{args.collection}_{args.target}_{args.arch}_"
                               f"{time.strftime('%Y%m%d-%H%M%S')}")
    run_dir = ROOT / "results" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    sampler = None
    if args.source_weights:
        # Joint runs only: show some collections more often (e.g. phone photos, which
        # are ~1/6 of the pooled training set) without changing the data itself.
        if not hasattr(train_ds, "sources"):
            raise SystemExit("--source-weights needs a joint collection (a+b)")
        w = dict(kv.split("=") for kv in args.source_weights.split(","))
        per_sample = torch.tensor([float(w.get(src, 1.0)) for src in train_ds.sources()])
        sampler = torch.utils.data.WeightedRandomSampler(per_sample, num_samples=len(train_ds),
                                                         replacement=True)
    if args.benign_per_epoch:
        if args.target != "triage":
            raise SystemExit("--benign-per-epoch needs --target triage")
        sampler = BenignSubsetSampler(train_ds.targets(), train_ds.class_to_idx["benign"],
                                      args.benign_per_epoch, args.seed)
    loaders = (
        DataLoader(train_ds, batch_size=args.batch_size, shuffle=sampler is None,
                   sampler=sampler,
                   num_workers=args.workers, persistent_workers=args.workers > 0,
                   drop_last=True),
        DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                   num_workers=args.workers, persistent_workers=args.workers > 0),
    )

    model, head = build_model(args.arch, len(class_names))
    if args.init_from:
        state = torch.load(args.init_from, map_location="cpu", weights_only=True)
        own = model.state_dict()
        # A checkpoint trained for a different label space (e.g. 3-class triage
        # pretraining before 8-class fine-tuning) keeps its backbone; layers
        # whose shape differs (the classifier head) start fresh.
        skipped = [k for k, v in state.items() if k in own and own[k].shape != v.shape]
        state = {k: v for k, v in state.items() if k not in skipped}
        model.load_state_dict(state, strict=not skipped)
        if skipped:
            print(f"init: skipped mismatched layers {skipped}")
        print(f"initialised from {args.init_from}")
    if args.fusion:
        from data.fusion import FusionNet
        model = FusionNet(model, len(class_names))
        head = model.head
    model = model.to(device)

    if args.weighting == "none":
        weights = None
    else:
        weights = train_ds.class_weights(args.weighting).to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights,
                                        label_smoothing=args.label_smoothing)
    if args.distill_from:
        teacher, _ = build_model(args.distill_arch, len(class_names))
        teacher.load_state_dict(torch.load(args.distill_from, map_location="cpu", weights_only=True))
        teacher = teacher.to(device).eval()
        loss_fn = DistillLoss(loss_fn, teacher, args.distill_alpha, args.distill_temp)
        print(f"distilling from {args.distill_from} ({args.distill_arch}), "
              f"alpha {args.distill_alpha}, T {args.distill_temp}")

    config = {
        **vars(args),
        "run_id": run_id,
        "device": str(device),
        "class_names": class_names,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "sources": getattr(train_ds, "source_counts", lambda: None)(),
        "class_counts": {c: int(n) for c, n in
                         zip(class_names, train_ds.class_counts().tolist())},
        "class_weights": (None if weights is None
                          else [round(w, 4) for w in weights.cpu().tolist()]),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"run {run_id} on {device}")
    print(f"  train {len(train_ds)}  val {len(val_ds)}  classes {class_names}")

    history: list[dict] = []
    best = {"macro_f1": -1.0}
    resume_state = None

    last_path = run_dir / "last.pt"
    if args.resume and last_path.exists():
        resume_state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(resume_state["model"])
        history = resume_state["history"]
        best = resume_state["best"]
        print(f"resuming from {last_path.name}: stage={resume_state['stage']} "
              f"epoch={resume_state['epoch']} best_macro_f1={best['macro_f1']:.4f}")
    elif args.resume:
        print("--resume given but no last.pt found; starting fresh")

    head_done = resume_state is not None and resume_state["stage"] == "full"

    if not head_done:
        print("stage 1: frozen backbone, head only")
        set_backbone_trainable(model, head, False)
        run_epochs(model, head, loaders, device, class_names, epochs=args.epochs_head,
                   lr=args.lr_head, weight_decay=args.weight_decay, loss_fn=loss_fn,
                   stage="head", history=history, best=best, run_dir=run_dir,
                   patience=0, resume_state=resume_state)
    else:
        print("stage 1 already complete")

    print("stage 2: full fine-tune")
    set_backbone_trainable(model, head, True)
    run_epochs(model, head, loaders, device, class_names, epochs=args.epochs_full,
               lr=args.lr_full, weight_decay=args.weight_decay, loss_fn=loss_fn,
               stage="full", history=history, best=best, run_dir=run_dir,
               patience=args.patience,
               resume_state=resume_state if head_done else None)

    (run_dir / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    (run_dir / "best_val_report.json").write_text(json.dumps(best, indent=2) + "\n")

    print(f"\nbest: stage={best['stage']} epoch={best['epoch']} "
          f"val macro F1={best['macro_f1']:.4f}")
    print(metrics.format_report(best["report"]))
    print(f"\nartifacts in results/runs/{run_id}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
