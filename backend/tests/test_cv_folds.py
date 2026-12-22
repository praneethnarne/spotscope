import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from data.cv_folds import folds, K
from data.split import group_key

ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_folds_partition_and_do_not_leak_patients():
    records = json.loads((ROOT / "data" / "pad_ufes_20" / "metadata.json").read_text())
    fs = folds(records)
    assert len(fs) == K
    pat = {r["isic_id"]: group_key(r, "patient") for r in records}
    test_sets = [{i for i, s in a.items() if s == "test"} for a in fs]
    assert sum(len(t) for t in test_sets) == len(records)
    assert set().union(*test_sets) == set(pat)
    for a in fs:
        sides = {}
        for i, s in a.items():
            sides.setdefault(pat[i], set()).add(s)
        assert all(len(v) == 1 for v in sides.values())
