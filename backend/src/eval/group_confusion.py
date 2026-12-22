"""Per-group confusion and the worst-confused pairs for the Level 1 groups models.

    python backend/src/eval/group_confusion.py --runs groups_effb2 groups_effb0

Reads the committed results/eval/<run>__groups_test.json (no model needed), writes
results/eval/group_confusion.json and results/figures/group_confusion.png.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]


def worst_pairs(cm: np.ndarray, names: list[str], top: int = 5) -> list[dict]:
    """Off-diagonal cells ranked by share of the true class sent to the wrong class."""
    totals = cm.sum(1)
    out = []
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j and cm[i, j]:
                out.append({"true": names[i], "predicted": names[j], "count": int(cm[i, j]),
                            "share_of_true": round(float(cm[i, j] / totals[i]), 3),
                            "true_support": int(totals[i])})
    return sorted(out, key=lambda r: (-r["share_of_true"], -r["count"]))[:top]


def analyse(run: str) -> dict:
    d = json.loads((ROOT / "results" / "eval" / f"{run}__groups_test.json").read_text())
    cm = np.array(d["confusion_matrix"])
    names = d["class_names"]
    return {"run": run, "n": int(cm.sum()), "accuracy": round(float(np.trace(cm) / cm.sum()), 4),
            "class_names": names, "confusion_matrix": cm.tolist(),
            "recall": {n: round(float(cm[i, i] / cm[i].sum()), 3) for i, n in enumerate(names)},
            "worst_pairs": worst_pairs(cm, names)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["groups_effb2", "groups_effb0"])
    args = ap.parse_args()
    res = [analyse(r) for r in args.runs]
    (ROOT / "results" / "eval" / "group_confusion.json").write_text(json.dumps(res, indent=1))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(res), figsize=(5.2 * len(res), 4.8), squeeze=False)
    for ax, r in zip(axes[0], res):
        cm = np.array(r["confusion_matrix"], float)
        norm = cm / cm.sum(1, keepdims=True)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        n = r["class_names"]
        ax.set_xticks(range(len(n)), n, rotation=35, ha="right")
        ax.set_yticks(range(len(n)), n)
        for i in range(len(n)):
            for j in range(len(n)):
                ax.text(j, i, f"{norm[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center",
                        fontsize=7, color="white" if norm[i, j] > 0.5 else "black")
        ax.set_title(f"{r['run']}  acc {r['accuracy']:.3f}")
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
    fig.tight_layout()
    (ROOT / "results" / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "results" / "figures" / "group_confusion.png", dpi=130)
    for r in res:
        print(r["run"], r["worst_pairs"][:3])


if __name__ == "__main__":
    main()
