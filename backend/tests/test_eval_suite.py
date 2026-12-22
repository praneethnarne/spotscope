"""Robustness damage is deterministic and size-preserving; deletion helpers are exact."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
from PIL import Image

from eval.robustness import DAMAGE, IN_TRAINING, NOT_IN_TRAINING, paired_diff_ci
from eval.gradcam_faithfulness import GRID, STEPS, auc, cell_scores, deletion_batch


def img():
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, (96, 128, 3), dtype=np.uint8))


def test_damage_is_seeded_and_keeps_size():
    assert set(IN_TRAINING).isdisjoint(NOT_IN_TRAINING)
    for name, fn in DAMAGE.items():
        for s in (1, 2, 3):
            a = fn(img(), s, np.random.default_rng([1, 2, s]))
            b = fn(img(), s, np.random.default_rng([1, 2, s]))
            assert a.size == (128, 96), name
            assert np.array_equal(np.asarray(a), np.asarray(b)), name


def test_paired_diff_is_zero_for_identical_predictions():
    y = np.array([0, 1, 2, 2, 1]); p = np.array([0, 1, 0, 2, 2])
    r = paired_diff_ci(y, p, p, n=200)
    assert r["diff"] == 0 and r["ci"] == [0.0, 0.0]


def test_cell_scores_and_deletion():
    cam = np.zeros((224, 224)); cam[:32, :32] = 1.0          # all heat in cell 0
    s = cell_scores(cam)
    assert s.shape == (GRID * GRID,) and s.argmax() == 0
    x = torch.zeros(3, 224, 224); filler = torch.ones(3, 224, 224)
    b = deletion_batch(x, filler, np.arange(GRID * GRID))
    assert b.shape[0] == len(STEPS)
    assert b[0].sum() == 0 and torch.equal(b[-1], filler)    # none removed .. all removed
    assert abs(auc(np.ones(len(STEPS))) - 1.0) < 1e-9
