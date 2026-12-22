import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from models_seg import SegNet, dice_iou  # noqa: E402


def test_segnet_output_matches_input_size():
    net = SegNet(pretrained=False).eval()
    assert net(torch.randn(2, 3, 64, 64)).shape == (2, 1, 64, 64)


def test_dice_iou_perfect_and_disjoint():
    y = torch.zeros(1, 1, 4, 4); y[..., :2] = 1
    big = torch.where(y > 0, torch.ones_like(y), -torch.ones_like(y))
    d, j = dice_iou(big, y)
    assert abs(float(d) - 1) < 1e-3 and abs(float(j) - 1) < 1e-3
    d, j = dice_iou(-big, y)
    assert float(d) < 1e-3 and float(j) < 1e-3
