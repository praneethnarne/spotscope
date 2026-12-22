"""Metadata fusion: PAD-UFES-20 images plus the patient's six yes/no answers.

The answers (itch, grew, hurt, changed, bleed, elevation) come from the original PAD-UFES-20
release (Mendeley Data, CC BY 4.0). The ISIC copies we train on dropped them, so
`match_pad_originals.py` matches each original to its ISIC copy by picture and writes
data/pad_ufes_20/fusion_answers.json.

FusionDataset yields ((image, answers), label); answers is a float tensor of 6 values.
"""
from __future__ import annotations

import json

import torch

from data.dataset import ROOT, ISICDataset

FIELDS = ["itch", "grew", "hurt", "changed", "bleed", "elevation"]


class FusionDataset(ISICDataset):
    def __init__(self, split, target="lesion_type", **kw):
        super().__init__("pad_ufes_20", split, target=target, **kw)
        data = json.loads((ROOT / "data" / "pad_ufes_20" / "fusion_answers.json").read_text())
        self.answers = data["answers"]
        missing = [r["isic_id"] for r in self.records if r["isic_id"] not in self.answers]
        if missing:
            raise ValueError(f"{len(missing)} records have no matched answers, e.g. {missing[:3]}")
        self.shuffle_answers: list[int] | None = None   # set by the null-check in eval

    def answers_of(self, i: int) -> torch.Tensor:
        if self.shuffle_answers is not None:
            i = self.shuffle_answers[i]
        a = self.answers[self.records[i]["isic_id"]]
        return torch.tensor([float(a[f]) for f in FIELDS])

    def __getitem__(self, i: int):
        x, y = super().__getitem__(i)
        return (x, self.answers_of(i)), y


class FusionNet(torch.nn.Module):
    """An image classifier whose per-class scores are shifted by the six answers.

    logits = base(image) + MLP(answers). The image model keeps its own pretrained path, so
    the answers can only add evidence, and the shift is inspectable per answer.
    """

    def __init__(self, base: torch.nn.Module, n_classes: int, n_answers: int = len(FIELDS)):
        super().__init__()
        self.base = base
        self.meta = torch.nn.Sequential(torch.nn.Linear(n_answers, 32), torch.nn.ReLU(),
                                        torch.nn.Linear(32, n_classes))
        torch.nn.init.zeros_(self.meta[-1].weight)       # start identical to the image model
        torch.nn.init.zeros_(self.meta[-1].bias)

    @property
    def head(self) -> torch.nn.Module:
        return torch.nn.ModuleList([self.base.classifier, self.meta])

    def forward(self, inp):
        x, a = inp
        return self.base(x) + self.meta(a)

