"""Who is in the SCIN data? Fitzpatrick and Monk skin-tone distribution per Level 1 group and split.

    python backend/src/eval/skin_tone_audit.py

Read from SCIN's own metadata (data/scin/manifest.json, case-level labels by SCIN's raters) and
our splits (data/scin/splits.json, unit = case). No model involved. Counts are images; a case
can have several images. Fitzpatrick: FST1-6 or unknown; Monk: 1-10 or unknown, also bucketed
light (1-3), medium (4-6), dark (7-10). The groups are the Level 1 groups; images with no group
(not used for the Level 1 model) are counted under "(no group)". Writes
results/eval/scin_skin_tone_audit.json.
"""
from __future__ import annotations

import json
import pathlib
from collections import Counter, defaultdict

ROOT = pathlib.Path(__file__).resolve().parents[3]
FST = [f"FST{i}" for i in range(1, 7)]


def monk_bucket(v):
    if v is None:
        return "unknown"
    return "light_1-3" if int(v) <= 3 else "medium_4-6" if int(v) <= 6 else "dark_7-10"


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    fst = Counter(r["fitzpatrick_skin_type"] or "unknown" for r in rows)
    monk = Counter(monk_bucket(r["monk_skin_tone_us"]) for r in rows)
    known_f = n - fst["unknown"]
    known_m = n - monk["unknown"]
    return {"images": n,
            "fitzpatrick": {k: fst.get(k, 0) for k in FST + ["unknown"]},
            "fitzpatrick_known_share": round(known_f / n, 4) if n else None,
            "fitzpatrick_5_6_share_of_known": round((fst["FST5"] + fst["FST6"]) / known_f, 4) if known_f else None,
            "monk_bucket": {k: monk.get(k, 0) for k in ("light_1-3", "medium_4-6", "dark_7-10", "unknown")},
            "monk_7_10_share_of_known": round(monk["dark_7-10"] / known_m, 4) if known_m else None}


def main() -> int:
    base = ROOT / "data" / "scin"
    manifest = json.loads((base / "manifest.json").read_text())
    assign = json.loads((base / "splits.json").read_text())["assignment"]
    cells: dict[tuple[str, str], list] = defaultdict(list)
    for r in manifest:
        split = assign.get(r["case_id"], "unassigned")
        g = r["group"] or "(no group)"
        for gg in (g, "ALL"):
            for ss in (split, "all"):
                cells[(gg, ss)].append(r)
    out = {"meta": {"source": "SCIN rater labels in data/scin/manifest.json", "split_unit": "case",
                    "images": len(manifest), "cases": len({r["case_id"] for r in manifest})},
           "by_group_and_split": {f"{g}|{s}": summarise(rows) for (g, s), rows in sorted(cells.items())}}
    dest = ROOT / "results" / "eval" / "scin_skin_tone_audit.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    for key, v in out["by_group_and_split"].items():
        if key.endswith("|all") or key.startswith("ALL"):
            print(f"{key:24} n={v['images']:5} FST known {v['fitzpatrick_known_share']}  FST5-6 of known {v['fitzpatrick_5_6_share_of_known']}  Monk 7-10 of known {v['monk_7_10_share_of_known']}")
    print(f"wrote {dest.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
