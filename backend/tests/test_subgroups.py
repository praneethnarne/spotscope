"""Subgroup slicing: labels come from the record, and small groups are flagged."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from eval.subgroups import age_band, fitzpatrick, skin_type_recorded, slice_report


def rec(**clinical):
    return {"metadata": {"clinical": clinical}}


def test_slice_labels():
    assert fitzpatrick(rec(fitzpatrick_skin_type="ii")) == "II"
    assert fitzpatrick(rec(fitzpatrick_skin_type="VI")) == "V-VI"
    assert fitzpatrick(rec()) == "unrecorded"
    assert skin_type_recorded(rec()) == "unrecorded"
    assert [age_band(rec(age_approx=a)) for a in (25, 40, 79, 85)] == ["<40", "40-59", "60-79", "80+"]


def test_small_or_malignant_poor_groups_are_flagged():
    names = ["benign", "indeterminate", "malignant"]
    y = np.array([0, 1, 2, 2]); p = np.array([0, 1, 2, 0])
    s = slice_report(y, p, names, n_boot=50)
    assert s["n"] == 4 and s["n_malignant"] == 2 and s["low_support"]
    assert s["per_class_recall"]["malignant"] == 0.5
