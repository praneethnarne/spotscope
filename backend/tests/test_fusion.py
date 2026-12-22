"""Fusion model: starts identical to the image model; answers only matter once trained."""
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from data.fusion import FIELDS, FusionNet  # noqa: E402


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.features = torch.nn.Linear(4, 4)
        self.classifier = torch.nn.Linear(4, 3)

    def forward(self, x):
        return self.classifier(self.features(x))


def test_fusion_starts_identical_to_image_model():
    base = Tiny()
    net = FusionNet(base, 3)
    x, a = torch.randn(5, 4), torch.randint(0, 2, (5, len(FIELDS))).float()
    assert torch.allclose(net((x, a)), base(x))


def test_answers_shift_scores_after_training_step():
    net = FusionNet(Tiny(), 3)
    with torch.no_grad():
        net.meta[-1].bias += torch.tensor([0.0, 1.0, 0.0])
    x, a = torch.randn(2, 4), torch.zeros(2, len(FIELDS))
    d = net((x, a)) - net.base(x)
    assert torch.allclose(d[:, 1], torch.ones(2)) and torch.allclose(d[:, 0], torch.zeros(2))


def test_head_covers_classifier_and_meta_only():
    net = FusionNet(Tiny(), 3)
    ids = {id(p) for p in net.head.parameters()}
    assert {id(p) for p in net.base.classifier.parameters()} <= ids
    assert {id(p) for p in net.meta.parameters()} <= ids
    assert not ({id(p) for p in net.base.features.parameters()} & ids)
