"""Figures for slides, read from results/eval/*.json.

    python backend/src/docs_gen/slide_figures.py

Writes results/figures/slide_models.png (accuracy and malignant recall by model, bootstrap CIs),
slide_safety.png (share of images referred vs malignant caught) and slide_skin_tone.png
(malignant recall by Fitzpatrick type on Fitzpatrick17k, with sample sizes).
"""
from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[3]
EV, FIG = ROOT / "results" / "eval", ROOT / "results" / "figures"
BLUE, ORANGE, GREY = "#2a6fb0", "#e08a1e", "#888888"


def load(n):
    p = EV / n
    return json.loads(p.read_text()) if p.exists() else None


def models():
    rows = [("EfficientNet-B0\n(deployed)", "pad_ft_effb0_phoneaug"), ("EfficientNet-B2", "pad_ft_effb2_phoneaug"),
            ("EfficientNet-B3", "pad_ft_effb3_phoneaug"), ("MobileNetV3-S", "pad_ft_mbv3s_phoneaug"),
            ("ResNet18", "pad_ft_r18_phoneaug"), ("B0 at 320 px", "pad_ft_effb0_320_phoneaug"),
            ("Dermatoscope\nonly", "ham_effb0_colab")]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    xs, labels = [], []
    for i, (lab, run) in enumerate(rows):
        d = load(f"{run}__pad_ufes_20_test__triage.json")
        if not d:
            continue
        ci = d["bootstrap_95ci"]["overall"]["accuracy"]
        ax.errorbar(i, d["accuracy"], yerr=[[d["accuracy"] - ci[0]], [ci[1] - d["accuracy"]]], fmt="o",
                    color=BLUE, capsize=4, label="accuracy (95% CI)" if not xs else None)
        ax.plot(i, d["per_class"]["malignant"]["recall"], "s", color=ORANGE,
                label="malignant recall" if not xs else None)
        xs.append(i); labels.append(lab)
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0.3, 1.0); ax.set_ylabel("PAD-UFES-20 test (333 phone photos)")
    ax.set_title("Every phone-trained model lands at about 0.8; differences are within noise")
    ax.legend(loc="lower left"); ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(FIG / "slide_models.png", dpi=150); plt.close(fig)


def safety():
    d = load("pad_ft_effb0_phoneaug__pad_ufes_20_safety_sweep.json")
    if not d:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for rule, color, name in (("abstain", BLUE, "decline when unsure (deployed rule)"),
                              ("refer", ORANGE, "refer by malignant probability")):
        pts = sorted((r["test"]["share_of_images_referred"], r["test"]["malignant_caught_or_referred"])
                     for r in d["rules"][rule].values())
        ax.plot(*zip(*pts), "o-", color=color, label=name)
    ax.set_xlabel("share of all images sent to a clinician"); ax.set_ylabel("malignant cases caught or referred")
    ax.set_ylim(0.9, 1.01); ax.grid(alpha=.3); ax.legend(loc="lower right")
    ax.set_title("Catching more malignant cases costs referrals")
    fig.tight_layout(); fig.savefig(FIG / "slide_safety.png", dpi=150); plt.close(fig)


def skin():
    d = load("pad_ft_effb0_phoneaug__fitzpatrick17k.json")
    if not d:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    types = list(d["by_fitzpatrick"])
    vals = [d["by_fitzpatrick"][t]["malignant_recall"] for t in types]
    ns = [d["by_fitzpatrick"][t]["n_malignant"] for t in types]
    ax.bar([t.replace("type_", "") for t in types], vals, color=BLUE)
    for i, (v, n) in enumerate(zip(vals, ns)):
        ax.text(i, v + .01, f"n={n}", ha="center", fontsize=8, color=GREY)
    ax.set_ylim(0, 1); ax.set_xlabel("Fitzpatrick skin type (I = lightest, VI = darkest)")
    ax.set_ylabel("malignant recall (Fitzpatrick17k)")
    ax.set_title("Lower for types III-V; type VI has too few images (n = malignant)")
    fig.tight_layout(); fig.savefig(FIG / "slide_skin_tone.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    models(); safety(); skin()
    print("wrote slide figures")
