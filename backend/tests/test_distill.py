import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from train.train import DistillLoss  # noqa: E402


def test_distill_loss_matches_teacher_and_blends():
    ce = torch.nn.CrossEntropyLoss()
    x = torch.zeros(4, 3)
    y = torch.tensor([0, 1, 2, 0])
    out = torch.randn(4, 3)
    same = DistillLoss(ce, lambda _x: out.detach(), alpha=1.0, temp=2.0)
    assert same(out, y, x).item() < 1e-6          # student == teacher -> no KD loss
    pure_ce = DistillLoss(ce, lambda _x: torch.randn(4, 3), alpha=0.0, temp=2.0)
    assert abs(pure_ce(out, y, x).item() - ce(out, y).item()) < 1e-6
    far = DistillLoss(ce, lambda _x: torch.tensor([[9.0, 0, 0]] * 4), alpha=1.0, temp=2.0)
    assert far(out, y, x).item() > 0.01


def test_benign_subset_sampler():
    from train.train import BenignSubsetSampler
    t = [0] * 100 + [2] * 5 + [1] * 2          # benign=0
    s = BenignSubsetSampler(t, 0, 10, seed=1)
    a, b = list(s), list(s)
    assert len(a) == len(s) == 17 and len(set(a)) == 17
    assert all(i >= 100 for i in range(100, 107) if i in a) and set(range(100, 107)) <= set(a)
    assert a != b                               # a different benign draw each epoch
