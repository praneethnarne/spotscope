"""Level 2 dataset: the cut-off, case-level splits and the refusal for thin groups."""

import json
import pathlib
import sys

import pytest
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from data import level2_dataset as l2  # noqa: E402


def make_scin(tmp: pathlib.Path, spec: dict[tuple[str, str], dict[str, int]]) -> pathlib.Path:
    """spec: (group, condition) -> {split: n_cases}; one image per case."""
    (tmp / "images").mkdir(parents=True)
    manifest, assign, k = [], {}, 0
    for (group, cond), per_split in spec.items():
        for split, n in per_split.items():
            for _ in range(n):
                case, img = f"c{k}", f"c{k}_1.jpg"
                Image.new("RGB", (8, 8)).save(tmp / "images" / img)
                manifest.append({"image": img, "case_id": case, "condition": cond, "group": group})
                assign[case] = split
                k += 1
    (tmp / "manifest.json").write_text(json.dumps(manifest))
    (tmp / "splits.json").write_text(json.dumps({"assignment": assign}))
    return tmp


SPEC = {
    ("rash", "Eczema"): {"train": 70, "val": 5, "test": 12},
    ("rash", "Urticaria"): {"train": 60, "val": 5, "test": 10},
    ("rash", "Rare rash"): {"train": 59, "val": 5, "test": 30},   # train below cut-off
    ("rash", "Thin test"): {"train": 200, "val": 5, "test": 9},   # test below cut-off
    ("bite_sting", "Insect Bite"): {"train": 300, "val": 50, "test": 50},
}


def test_cutoff_keeps_only_conditions_meeting_both_minimums(tmp_path):
    base = make_scin(tmp_path, SPEC)
    m, a = l2._load(base)
    kept, sup = l2.eligible_conditions("rash", m, a)
    assert kept == ["Eczema", "Urticaria"]
    assert sup["Rare rash"]["train"] == 59 and sup["Thin test"]["test"] == 9


def test_dataset_items_follow_case_split_and_classes(tmp_path):
    base = make_scin(tmp_path, SPEC)
    ds = l2.Level2Dataset("rash", "test", base=base)
    assert ds.classes == ["Eczema", "Urticaria"]
    assert len(ds) == 22 and ds.class_counts().tolist() == [12.0, 10.0]
    assert set(ds.sources) == {"scin"}
    x, y = ds[0]
    assert x.shape[0] == 3 and y in (0, 1)


def test_single_condition_group_is_refused(tmp_path):
    base = make_scin(tmp_path, SPEC)
    with pytest.raises(ValueError, match="no Level 2 model"):
        l2.Level2Dataset("bite_sting", "train", base=base)


def test_dataset_for_rejects_unknown_collection():
    with pytest.raises(ValueError):
        l2.dataset_for("pad_ufes_20", "train")


MERGE_SPEC = {
    ("rash", "Allergic Contact Dermatitis"): {"train": 40, "val": 2, "test": 6},
    ("rash", "CD - Contact dermatitis"): {"train": 30, "val": 2, "test": 5},
    ("rash", "Acute dermatitis, NOS"): {"train": 61, "val": 2, "test": 10},
    ("rash", "Urticaria"): {"train": 60, "val": 5, "test": 10},
}


def test_merge_mapping_is_exact():
    assert l2.MERGES["rash"] == {
        "Allergic Contact Dermatitis": "Contact dermatitis",
        "CD - Contact dermatitis": "Contact dermatitis",
        "Irritant Contact Dermatitis": "Contact dermatitis",
        "Acute dermatitis, NOS": "Dermatitis, NOS",
        "Acute dermatitis": "Dermatitis, NOS",
        "Acute vesicular dermatitis": "Dermatitis, NOS",
        "Chronic dermatitis, NOS": "Dermatitis, NOS",
        "Acute and chronic dermatitis": "Dermatitis, NOS",
    }


def test_merged_labels_are_pooled_before_the_cutoff(tmp_path):
    base = make_scin(tmp_path, MERGE_SPEC)
    m, a = l2._load(base)
    assert l2.eligible_conditions("rash", m, a)[0] == ["Acute dermatitis, NOS", "Urticaria"]
    kept, sup = l2.eligible_conditions("rash_merged", m, a)
    assert kept == ["Contact dermatitis", "Dermatitis, NOS", "Urticaria"]
    assert sup["Contact dermatitis"] == {"train": 70, "val": 4, "test": 11}
    ds = l2.Level2Dataset("rash_merged", "test", base=base)
    assert ds.class_counts().tolist() == [11.0, 10.0, 10.0]


def test_merge_for_unknown_group_is_refused():
    with pytest.raises(ValueError, match="no label merge"):
        l2.split_group("infection_merged")
