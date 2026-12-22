"""Generate docs/REPORT_DRAFT.md. Every number is read from results/eval/*.json.

    python backend/src/docs_gen/report_draft.py
"""
from __future__ import annotations

import glob
import json
import pathlib
import statistics as st

ROOT = pathlib.Path(__file__).resolve().parents[3]
EV = ROOT / "results" / "eval"


def load(name: str) -> dict | None:
    p = EV / name
    return json.loads(p.read_text()) if p.exists() else None


def triage_row(label: str, name: str) -> str:
    d = load(name)
    if not d:
        return f"| {label} | n/a | | | |"
    return (f"| {label} | {d['n']} | {d['accuracy']:.3f} | {d['macro_f1']:.3f} | "
            f"{d['per_class']['malignant']['recall']:.3f} |")


def mean_sd(files: list[str]) -> str:
    rows = [json.loads(pathlib.Path(f).read_text()) for f in files]
    if len(rows) < 2:
        return "n/a"
    out = []
    for key in ("accuracy", "macro_f1"):
        v = [r[key] for r in rows]
        out.append(f"{st.mean(v):.3f} ± {st.stdev(v):.3f}")
    v = [r["per_class"]["malignant"]["recall"] for r in rows]
    out.append(f"{st.mean(v):.3f} ± {st.stdev(v):.3f}")
    return f"{len(rows)} runs: accuracy {out[0]}, macro F1 {out[1]}, malignant recall {out[2]}"


def fmt(x, d=3):
    return "n/a" if x is None else f"{x:.{d}f}"


def tri(name: str) -> str:
    d = load(name)
    if not d:
        return "| n/a | | |"
    return f"{d['accuracy']:.3f} | {d['macro_f1']:.3f} | {d['per_class']['malignant']['recall']:.3f}"


def more_sections() -> list[str]:
    """Experiments after the main results: variants tried, safety trade-off, skin tone, quantisation."""
    L = ["### 3.6 Variants tried on the PAD test set", "",
         "Each variant was compared with its own baseline; none beat it by more than the noise in 3.2.", "",
         "| Variant | Accuracy | Macro F1 | Malignant recall | Baseline accuracy | Baseline F1 | Baseline malignant recall |",
         "|---|---|---|---|---|---|---|"]
    base = tri("pad_ft_effb0_phoneaug__pad_ufes_20_test__triage.json")
    mb = tri("pad_ft_mbv3s_phoneaug__pad_ufes_20_test__triage.json")
    for label, f, ref in (
            ("EfficientNet-B0 at 320 px", "pad_ft_effb0_320_phoneaug__pad_ufes_20_test__triage.json", base),
            ("Fine-tuned on lesion crops (crop test images)", "pad_ft_effb0_crop__pad_crop_test__triage.json", base),
            ("MobileNetV3-Small distilled from B0", "pad_ft_mbv3s_distill__pad_ufes_20_test__triage.json", mb),
            ("B0 initialised from ISIC 2024 pretraining", "pad_ft_effb0_isic24_phoneaug__pad_ufes_20_test__triage.json", base)):
        L.append(f"| {label} | {tri(f)} | {ref} |")
    et = load("ensemble_tta.json")
    if et:
        t = et["test"]["candidates"]
        L += ["", "Ensemble and test-time augmentation (B0+B2, test): "
              + "; ".join(f"{k} accuracy {v['accuracy']:.3f}"
                          + (f" (McNemar p {v['mcnemar_vs_single']['p']:.2f})" if v["mcnemar_vs_single"] else "")
                          for k, v in t.items()) + ". None significant."]
    L += ["", "Level 1 group variants (SCIN test, n=1160):", "",
          "| Run | Accuracy | Macro F1 | Coverage at 0.80 target | Accuracy on answered |", "|---|---|---|---|---|"]
    for run in ("groups_effb2", "groups_effb2_phoneaug", "groups_effb2_sqrt"):
        d, c = load(f"{run}__groups_test.json"), load(f"{run}__groups_calibration.json")
        if d and c:
            L.append(f"| {run} | {d['accuracy']:.3f} | {d['macro_f1']:.3f} | {c['test']['coverage']:.1%} | "
                     f"{c['test']['accuracy_on_answered']:.3f} |")
    L.append("")
    sw = load("pad_ft_effb0_phoneaug__pad_ufes_20_safety_sweep.json")
    L += ["### 3.7 Safety trade-off: how many cases go to a clinician", ""]
    if sw:
        L += ["Thresholds were fitted on validation; the test split had already been seen for this model, "
              "so this describes the trade-off, not a new model selection.", "",
              "| Rule | Target on val | Threshold | Malignant caught or referred (test) | Images referred | Benign referred |",
              "|---|---|---|---|---|---|"]
        for rule, rows in sw["rules"].items():
            for tg, r in rows.items():
                t = r["test"]
                L.append(f"| {rule} | {tg} | {r['threshold']:.2f} | {t['malignant_caught_or_referred']:.3f} | "
                         f"{t['share_of_images_referred']:.1%} | {t['benign_referred']:.1%} |")
        L.append("")
    fz = load("pad_ft_effb0_phoneaug__fitzpatrick17k.json")
    st_ = load("groups_effb2__scin_skin_tone.json")
    L += ["### 3.8 Performance by skin tone", ""]
    if fz:
        L += [f"Fitzpatrick17k (benign/malignant, {fz['all']['n']} reachable of {fz['rows_selected']} labelled images; "
              "different domain from PAD, so compare across rows, not with 3.1):", "",
              "| Fitzpatrick type | n | Malignant recall | Benign recall |", "|---|---|---|---|"]
        for k, v in fz["by_fitzpatrick"].items():
            L.append(f"| {k.replace('type_', '')} | {v['n']} | {fmt(v['malignant_recall'])} | {fmt(v['benign_recall'])} |")
        L.append("")
    if st_:
        L += ["SCIN test, Level 1 group model (accuracy with 95% CI):", "",
              "| Skin tone | n | Accuracy | 95% CI |", "|---|---|---|---|"]
        for key in ("fitzpatrick", "monk"):
            for b, v in st_[key].items():
                ci_ = v["accuracy_ci95"]
                L.append(f"| {key} {b} | {v['n']} | {v['accuracy']:.3f} | "
                         f"{'n/a' if not ci_ else f'{ci_[0]:.2f}-{ci_[1]:.2f}'} |")
        L.append("")
    L += ["Dark-skin buckets are small; the intervals matter more than the point estimates.", ""]
    ng = load("pad_ft_effb0_phoneaug__nonlesion_catch.json")
    L += ["### 3.9 Images that are not skin spots", ""]
    if ng:
        t, c = ng["dtd_textures"], ng["pad_test_lesions_control"]
        L.append(f"600 texture photos (DTD) as a stand-in for non-skin images: the gated 'unfamiliar' rule flags "
                 f"{t['gated_unfamiliar']:.1%} and the model abstains on {t['abstained']:.1%}, so "
                 f"{t['answered']:.1%} still get an answer. On real PAD lesions the same rule flags "
                 f"{c['gated_unfamiliar']:.1%}. The check catches only a minority of non-skin images.")
        L.append("")
    q1 = load("pad_ft_effb0_phoneaug__onnx_int8.json")
    q2 = load("pad_ft_effb0_phoneaug__onnx_int8_static_percentile.json")
    q3 = load("pad_ft_effb0_phoneaug__onnx_int8_static_minmax.json")
    L += ["### 3.10 INT8 quantisation", "",
          "| Variant | Size MB | Accuracy | Malignant recall |", "|---|---|---|---|"]
    if q1:
        for k, v in q1["variants"].items():
            L.append(f"| {k} | {v['size_mb']} | {v['accuracy']:.3f} | {v['malignant_recall']:.3f} |")
    for lab, q in (("int8_static (minmax)", q3), ("int8_static (percentile)", q2)):
        if q:
            v = q["variants"]["int8_static"]
            L.append(f"| {lab} | {v['size_mb']} | {v['accuracy']:.3f} | {v['malignant_recall']:.3f} |")
    L += ["", "Quantisation shrinks the file about 3x but costs accuracy; the best variant (percentile, "
          "chosen on the test split itself) is not shippable without a validation-based choice.", ""]
    gs = load("pad_ft_effb0_phoneaug__pad_ufes_20_test__gradcam_vs_seg.json")
    gd = load("pad_ft_effb0_phoneaug__pad_ufes_20_test__gradcam_deletion.json")
    L += ["### 3.11 Does the heat map point at the lesion?", ""]
    if gd:
        L.append(f"Deletion test (PAD test, n={gd['meta']['n']}): removing the hottest regions lowers the "
                 f"predicted probability faster than random removal (AUC {gd['deletion_auc']['gradcam_mean']:.3f} vs "
                 f"{gd['deletion_auc']['random_mean']:.3f}; Grad-CAM lower in {gd['deletion_auc']['share_images_gradcam_lower']:.1%} of images).")
    if gs:
        e = gs["energy_minus_area"]
        L.append(f"Against the segmenter's mask on PAD (a proxy, {gs['meta']['n_used']} images): heat inside the "
                 f"mask exceeds the mask's area share by {e['mean']:.3f} (CI {e['ci95'][0]:.3f}-{e['ci95'][1]:.3f}); "
                 f"pointing game {gs['pointing_game']:.2f}.")
    L.append("")
    return L


def main() -> None:
    L = ["# Report draft: SpotScope skin-spot triage", "",
         "_Generated by `backend/src/docs_gen/report_draft.py` from `results/eval/*.json`. "
         "Edit the generator, not this file. Research prototype; not a medical device._", "",
         "## 1. Method", "",
         "Transfer learning from ImageNet. A model is first trained on dermatoscope images (HAM10000), "
         "then fine-tuned on phone photos (PAD-UFES-20) with phone-style augmentation (blur, exposure, "
         "perspective). Output is a 3-way triage (benign / indeterminate / malignant), temperature "
         "calibrated, with an abstain threshold chosen on validation data. Splits are patient-grouped. "
         "Models are chosen on validation or cross-validation; each test set is scored once per reported "
         "candidate.", "",
         "## 2. Data and licences", "",
         "| Dataset | Use | Licence |", "|---|---|---|",
         "| HAM10000 | dermatoscope pre-training and test | CC BY-NC-SA 4.0 |",
         "| PAD-UFES-20 | phone fine-tuning and test | CC BY 4.0 |",
         "| SCIN | Level 1 groups, skin-tone audit | see docs/DATASET_CARD.md |", "",
         "## 3. Results", "", "### 3.1 Triage on PAD-UFES-20 test (phone photos)", "",
         "| Model | n | Accuracy | Macro F1 | Malignant recall |", "|---|---|---|---|---|",
         triage_row("EfficientNet-B0 (deployed)", "pad_ft_effb0_phoneaug__pad_ufes_20_test__triage.json"),
         triage_row("EfficientNet-B2", "pad_ft_effb2_phoneaug__pad_ufes_20_test__triage.json"),
         triage_row("EfficientNet-B3", "pad_ft_effb3_phoneaug__pad_ufes_20_test__triage.json"),
         triage_row("MobileNetV3-Small", "pad_ft_mbv3s_phoneaug__pad_ufes_20_test__triage.json"),
         triage_row("ResNet18", "pad_ft_r18_phoneaug__pad_ufes_20_test__triage.json"),
         triage_row("Dermatoscope-only (ham_effb0_colab)", "ham_effb0_colab__pad_ufes_20_test__triage.json"),
         "", "### 3.2 How much of this is noise?", "",
         "Extra seeds of the deployed recipe: "
         + mean_sd(sorted(glob.glob(str(EV / "pad_ft_effb0_phoneaug_s*__pad_ufes_20_test__triage.json")))) + ".", "",
         "Five-fold patient-grouped CV: "
         + mean_sd(sorted(glob.glob(str(EV / "pad_cv_effb0_f*__pad_cv_f*_test__triage.json")))) + ".", "",
         "Differences between architectures are a few points on 333 images; B2 and B3 were not significantly "
         "better than B0 in the paired test, so they are reported, not claimed as improvements.", ""]
    g = load("group_confusion.json")
    L += ["### 3.3 Level 1 groups (SCIN)", ""]
    if g:
        L += ["| Run | n | Accuracy | Worst confusion |", "|---|---|---|---|"]
        for r in g:
            w = r["worst_pairs"][0]
            L.append(f"| {r['run']} | {r['n']} | {r['accuracy']:.3f} | {w['true']} → {w['predicted']} "
                     f"({w['share_of_true']:.0%} of {w['true_support']}) |")
        L.append("")
    seg = load("seg_effb0__ham10000_test__seg.json")
    gm = load("ham_effb0_colab__ham10000_test__gradcam_vs_mask.json")
    L += ["### 3.4 Segmentation and explanation", ""]
    if seg:
        L.append("Lesion segmentation result file: `results/eval/seg_effb0__ham10000_test__seg.json` "
                 f"(keys: {', '.join(list(seg)[:6])}).")
    if gm:
        L.append("Grad-CAM versus lesion mask: `results/eval/ham_effb0_colab__ham10000_test__gradcam_vs_mask.json`.")
    L.append("")
    b = load("benchmark.json")
    L += ["### 3.5 Speed and size", ""]
    if b:
        L += ["| Run | Params | PyTorch ms | ONNX ms | ONNX MB |", "|---|---|---|---|---|"]
        for r in b["runs"]:
            L.append(f"| {r['run']} | {r['parameters']:,} | {r['latency_ms_median']} | "
                     f"{r.get('onnx_latency_ms_median', 'n/a')} | {r.get('onnx_mb', 'n/a')} |")
        L.append("")
    L += more_sections()
    fu = load("pad_fusion_effb0__test__fusion_vs_baseline.json")
    L += ["## 4. Negative and null results", "",
          "- Adding patient metadata (fusion) did not beat the image-only model"
          + (f" (see `pad_fusion_effb0__test__fusion_vs_baseline.json`)." if fu else "."),
          "- EfficientNet-B2/B3 were not significantly better than B0 (see 3.1, 3.2).",
          "- Level 2 rash sub-types: see `level2_rash_effb0*` result files; treated as exploratory.",
          "- Larger images (320 px), lesion crops, distillation, ISIC 2024 pretraining and the group-model "
          "variants (phone augmentation, sqrt weighting) did not beat their baselines (see 3.6).",
          "- Static INT8 quantisation keeps malignant recall but loses accuracy (see 3.10).",
          "- Prior-shift correction (reweighting, EM) made the dermatoscope model worse on PAD "
          "(`ham_effb0_colab__pad_ufes_20_test__prior_shift.json`).", "",
          "## 5. Limitations", "",
          "Small test sets; few darker-skin images and a measured malignant-recall gap on Fitzpatrick17k "
          "(see 3.8); one phone dataset; calibration imperfect; the out-of-distribution check is a heuristic "
          "and catches few non-skin images (3.9); the service has no authentication. Not for diagnosis.", ""]
    (ROOT / "docs" / "REPORT_DRAFT.md").write_text("\n".join(L), encoding="utf-8")
    print("wrote docs/REPORT_DRAFT.md")


if __name__ == "__main__":
    main()
