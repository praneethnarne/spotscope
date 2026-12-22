"""Level 2 dataset: which condition, within one Level 1 group (SCIN phone photos).

    Level2Dataset("rash", "train")

Classes are the SCIN conditions of that group with enough images to learn and to test:
at least MIN_TRAIN training images AND at least MIN_TEST test images, counted on the
committed case-level SCIN split (data/scin/splits.json), so a case never sits on both
sides. Conditions below the cut-off are left out, not lumped into "other": an "other"
class made of a dozen unrelated conditions would teach nothing useful and would hide
how little data there is. `eligible_conditions` reports every condition with its
support so the cut-off and what it removed are visible.

Groups with fewer than two eligible conditions have no Level 2 model (bite_sting is a
single condition; wound_scar and SCIN's spot_growth have too few images -- spot_growth
lesion types are covered by the PAD-UFES-20 lesion-type models instead).

A group name ending in "_merged" (e.g. "rash_merged") applies MERGES[group] first: SCIN
labels that name the same disease at different levels of detail become one class, so the
model is not asked to tell "Allergic Contact Dermatitis" from "CD - Contact dermatitis".
The cut-off is applied after merging.
"""

from __future__ import annotations

import collections
import json
import pathlib
import sys
from typing import Literal

import torch
from PIL import Image
from torch.utils.data import Dataset

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from data.dataset import IMAGE_SIZE, build_transforms  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
SCIN = ROOT / "data" / "scin"
MIN_TRAIN = 60
MIN_TEST = 10

# SCIN label -> merged label, per group. Named dermatitis types with their own cause and
# look (seborrheic, stasis, perioral, photodermatitis, lichenified) are left separate.
MERGES: dict[str, dict[str, str]] = {
    "rash": {
        "Allergic Contact Dermatitis": "Contact dermatitis",
        "CD - Contact dermatitis": "Contact dermatitis",
        "Irritant Contact Dermatitis": "Contact dermatitis",
        "Acute dermatitis, NOS": "Dermatitis, NOS",
        "Acute dermatitis": "Dermatitis, NOS",
        "Acute vesicular dermatitis": "Dermatitis, NOS",
        "Chronic dermatitis, NOS": "Dermatitis, NOS",
        "Acute and chronic dermatitis": "Dermatitis, NOS",
    },
}


def split_group(group: str) -> tuple[str, dict[str, str]]:
    """'rash_merged' -> ('rash', MERGES['rash']); 'rash' -> ('rash', {})."""
    if group.endswith("_merged"):
        base = group[: -len("_merged")]
        if base not in MERGES:
            raise ValueError(f"no label merge defined for group {base!r}")
        return base, MERGES[base]
    return group, {}


def _load(base: pathlib.Path = SCIN):
    manifest = json.loads((base / "manifest.json").read_text())
    assign = json.loads((base / "splits.json").read_text())["assignment"]
    return manifest, assign


def support_by_condition(group: str, manifest, assign) -> dict[str, dict[str, int]]:
    group, merge = split_group(group)
    counts: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in manifest:
        if r.get("group") == group and assign.get(r["case_id"]) in ("train", "val", "test"):
            counts[merge.get(r["condition"], r["condition"])][assign[r["case_id"]]] += 1
    return {c: {s: int(v[s]) for s in ("train", "val", "test")} for c, v in counts.items()}


def eligible_conditions(group: str, manifest=None, assign=None,
                        min_train: int = MIN_TRAIN, min_test: int = MIN_TEST) -> tuple[list[str], dict]:
    """(kept conditions sorted by training support, full support table)."""
    if manifest is None:
        manifest, assign = _load()
    sup = support_by_condition(group, manifest, assign)
    kept = sorted((c for c, s in sup.items() if s["train"] >= min_train and s["test"] >= min_test),
                  key=lambda c: (-sup[c]["train"], c))
    return kept, sup


class Level2Dataset(Dataset):
    def __init__(self, group: str, split: Literal["train", "val", "test"],
                 image_size: int = IMAGE_SIZE, phone_aug: bool = False,
                 base: pathlib.Path = SCIN):
        manifest, assign = _load(base)
        self.group, self.split = group, split
        self.classes, self.support = eligible_conditions(group, manifest, assign)
        if len(self.classes) < 2:
            raise ValueError(f"group {group!r} has {len(self.classes)} condition(s) meeting the "
                             f"cut-off (train >= {MIN_TRAIN}, test >= {MIN_TEST}); no Level 2 model")
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        raw_group, merge = split_group(group)
        self.merge = merge
        label = lambda r: merge.get(r["condition"], r["condition"])  # noqa: E731
        items = [(base / "images" / r["image"], self.class_to_idx[label(r)])
                 for r in manifest
                 if r.get("group") == raw_group and label(r) in self.class_to_idx
                 and assign.get(r["case_id"]) == split]
        present = [it for it in items if it[0].exists()]
        self.missing = len(items) - len(present)
        if self.missing:
            print(f"Level2Dataset[{group}/{split}]: {self.missing} listed image(s) not on disk, skipped")
        self.items = present
        self.transform = build_transforms(train=(split == "train"), image_size=image_size,
                                          phone_aug=phone_aug and split == "train")

    @property
    def sources(self) -> list[str]:
        return ["scin"] * len(self.items)

    def targets(self) -> list[int]:
        return [t for _, t in self.items]

    def class_counts(self) -> torch.Tensor:
        counts = torch.zeros(len(self.classes))
        for t in self.targets():
            counts[t] += 1
        return counts

    def class_weights(self, scheme: str = "balanced") -> torch.Tensor:
        counts = self.class_counts()
        present = counts > 0
        w = torch.zeros(len(self.classes))
        w[present] = counts.sum() / (present.sum() * counts[present])
        if scheme == "sqrt":
            w[present] = w[present].sqrt()
        elif scheme != "balanced":
            raise ValueError(f"unknown weighting scheme: {scheme!r}")
        return w

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        path, target = self.items[i]
        with Image.open(path) as img:
            x = self.transform(img.convert("RGB"))
        return x, target


def dataset_for(collection: str, split: str, **kw):
    """Build the dataset named by a run's collection: 'groups' or 'level2_<group>'."""
    if collection == "groups":
        from data.group_dataset import GroupDataset
        return GroupDataset(split, **kw)
    if collection.startswith("level2_"):
        return Level2Dataset(collection[len("level2_"):], split, **kw)
    raise ValueError(f"not a group-style collection: {collection!r}")
