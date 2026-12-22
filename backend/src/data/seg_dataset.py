"""HAM10000 lesion segmentation: image + the dataset's own expert mask.

Masks: HAM10000_segmentations_lesion_tschandl.zip (Harvard Dataverse doi:10.7910/DVN/DBW86T,
CC BY-NC 4.0, ~10k masks), unpacked to data/ham10000/segmentations/. Splits are HAM10000's own
lesion-grouped train/val/test (data/ham10000/splits.json), so no lesion crosses splits.
Records without a mask are left out.
"""
from __future__ import annotations

import json
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data.dataset import IMAGE_SIZE, ROOT

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class SegDataset(Dataset):
    def __init__(self, split: str, size: int = IMAGE_SIZE, augment: bool | None = None, base=None):
        base = base or ROOT / "data" / "ham10000"
        records = json.loads((base / "metadata.json").read_text())
        assign = json.loads((base / "splits.json").read_text())["assignment"]
        self.images, self.masks = base / "images", base / "segmentations"
        self.ids = [r["isic_id"] for r in records if assign[r["isic_id"]] == split
                    and (self.masks / f"{r['isic_id']}_segmentation.png").exists()]
        self.size = size
        self.augment = (split == "train") if augment is None else augment
        self.split = split

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        iid = self.ids[i]
        img = Image.open(self.images / f"{iid}.jpg").convert("RGB").resize((self.size,) * 2, Image.BILINEAR)
        msk = Image.open(self.masks / f"{iid}_segmentation.png").convert("L").resize((self.size,) * 2, Image.NEAREST)
        if self.augment:
            if random.random() < 0.5:
                img, msk = img.transpose(Image.FLIP_LEFT_RIGHT), msk.transpose(Image.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                img, msk = img.transpose(Image.FLIP_TOP_BOTTOM), msk.transpose(Image.FLIP_TOP_BOTTOM)
            k = random.randint(0, 3)
            if k:
                img, msk = img.rotate(90 * k), msk.rotate(90 * k)
        x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).permute(2, 0, 1)
        x = (x - torch.tensor(MEAN)[:, None, None]) / torch.tensor(STD)[:, None, None]
        y = torch.from_numpy((np.asarray(msk) > 127).astype(np.float32))[None]
        return x, y
