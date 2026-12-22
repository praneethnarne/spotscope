# SpotScope

*Formerly MEdAI. The web interface is in [`praneethnarne/medai-mockup`](https://github.com/praneethnarne/medai-mockup).*

Explainable AI for dermatological screening. Final-year project, MLR Institute of
Technology. **Research prototype, not a medical device.**

> This is a public copy of the project's private development repository, shared for review.
> `./setup.sh` installs everything, downloads both main datasets, builds the splits and runs
> the tests.

SpotScope classifies a photo of a skin lesion into a triage level and one of eight lesion
types, explains the prediction with a Grad-CAM heatmap, declines to answer when it is not
confident, and turns the result into practical care guidance. It is built for phone
photos, not only dermatoscope images.

## Status

| Component | Status |
|---|---|
| Dataset pipeline | done — HAM10000 + PAD-UFES-20 from ISIC, verified, lesion/patient-level splits |
| Baseline model | done — EfficientNet-B0 on HAM10000 (`results/runs/ham_effb0_colab`) |
| Phone-photo fine-tune | done — PAD-UFES-20, with and without phone-capture augmentation |
| Calibration + abstention | done — temperature scaling, threshold chosen on validation |
| Grad-CAM | done in the demo; deletion test passed (faithful to the model); measured against HAM10000 lesion masks (see `docs/RESULTS_2026-12.md`) |
| Care guidance | done — `backend/src/demo/care.py`, no drug names |
| Web demo | done — Gradio server (`backend/src/demo/app.py`) with JSON endpoints for the React interface (`praneethnarne/medai-mockup`): `/predict_json` (phone-photo model) and, with `--derm-run`, `/predict_json_derm` (dermatoscope model) |
| Joint training (HAM10000 + PAD-UFES-20) | done — `joint_effb0_phoneaug`; evaluated below; **not deployed** |
| Architecture comparison | done — EfficientNet-B0/B2/B3, MobileNetV3-Small, ResNet18; B2/B3 not significantly better than B0 (`docs/RESULTS_2026-12.md`) |
| Segmentation head | done — `seg_effb0` on HAM10000 masks; Dice and IoU in `docs/RESULTS_2026-12.md` |
| Backend API | JSON endpoints above; no separate service yet |

Training runs on a free Colab GPU or locally. Model weights are not included in this copy.

## Results

Latest runs (candidates, fusion, Level 2, segmentation, Grad-CAM vs masks, prior shift, quality gate, ONNX, SCIN skin-tone audit): `docs/RESULTS_2026-12.md`, generated from `results/eval/*.json`.

All numbers are on held-out **test** sets, at the triage level (benign / indeterminate /
malignant), with 95% bootstrap confidence intervals. Each is read from the file named
beside it under `results/eval/`.

**Phone photos (PAD-UFES-20 test, 333 images)**

| Model | Accuracy | Macro F1 | Malignant recall | Source |
|---|---|---|---|---|
| Trained on dermatoscope images only | 0.450 [0.396, 0.505] | 0.380 [0.333, 0.426] | 0.509 | `ham_effb0_colab__pad_ufes_20_test__triage.json` |
| + fine-tuned on phone photos | 0.793 [0.748, 0.838] | 0.776 [0.725, 0.823] | 0.877 | `pad_ft_effb0__pad_ufes_20_test__triage.json` |
| + phone-capture augmentation (deployed) | **0.811** [0.769, 0.850] | **0.801** [0.755, 0.844] | **0.908** | `pad_ft_effb0_phoneaug__pad_ufes_20_test__triage.json` |

The augmented run was chosen on validation macro F1 (0.676 vs 0.614). On test its lead is
inside the confidence intervals, so the claim is "did not hurt", not "proven better".

**Dermatoscope images (HAM10000 test, 1,656 images)**

| Model | Accuracy | Macro F1 | Malignant recall | Malignant precision |
|---|---|---|---|---|
| Trained on dermatoscope images | 0.872 [0.855, 0.887] | 0.621 [0.562, 0.673] | 0.700 | 0.667 |
| Deployed phone-photo model | 0.598 [0.576, 0.620] | 0.392 [0.364, 0.421] | 0.729 | 0.293 |

The deployed model over-flags dermatoscope images as malignant — it learned PAD-UFES-20's
case mix (about half malignant). It is a phone-photo model; joint training is next. Until
then the demo routes photos the user marks as dermatoscopic to the dermatoscope model.

**Joint model: one model for both kinds of photo** (`joint_effb0_phoneaug__*_test__triage.json`,
`results/runs/joint_effb0_phoneaug/calibration.json`)

| Test set | Model | Accuracy | Macro F1 | Malignant recall | Malignant precision |
|---|---|---|---|---|---|
| Phone photos (333) | deployed phone model | 0.811 [0.769, 0.850] | 0.801 [0.755, 0.844] | **0.908** | 0.783 |
| Phone photos (333) | joint | 0.799 [0.754, 0.838] | 0.796 [0.751, 0.836] | 0.798 | 0.823 |
| Dermatoscope (1,656) | deployed phone model | 0.598 [0.576, 0.620] | 0.392 [0.364, 0.421] | 0.729 | 0.293 |
| Dermatoscope (1,656) | joint | **0.873** [0.856, 0.888] | 0.636 [0.567, 0.694] | 0.673 | **0.678** |

Joint training fixes the dermatoscope over-flagging (malignant precision 0.293 → 0.678) and
matches the dedicated dermatoscope model there (0.872 accuracy), but on phone photos it
catches fewer cancers when always answering (malignant recall 0.908 → 0.798). Calibrated at
threshold 0.72 it answers 68.5% of phone photos and flags or refers 92.0% of malignant cases
[87.4%, 95.7%], vs 87.1% answered and 94.5% for the deployed model. Its unfamiliar-image check
flags 11.1% of real phone-photo lesions (deployed: 3.6%) — not yet investigated. Decision so
far: keep the two-route demo (phone model + dermatoscope model); the joint model is not
deployed. Its photo-damage comparison with the deployed model is in
`robustness__joint_vs_deployed__pad_ufes_20_test.json`.

**Dermatoscope model calibration** (`ham_effb0_colab__ham10000_calibration.json`)

Temperature 0.55, fitted on HAM10000 validation; ECE 0.186 → 0.089 on test. Threshold
**0.79**, chosen on validation for at least 90% of malignant cases flagged or referred. On
test (1,656 images, 303 malignant) it answers 68.3% [66.1%, 70.6%], is 90.7% accurate on
those [89.2%, 92.5%], and 88.1% of malignant cases [84.2%, 91.6%] are flagged or referred —
below the 90% target that was met on validation.

**Calibration and abstention** (`pad_ft_effb0_phoneaug__pad_ufes_20_calibration.json`)

Temperature 0.80, fitted on validation; calibration error (ECE) 0.058 → 0.054 on test. The
demo declines below a triage confidence of **0.64**, chosen on validation so that at least
90% of malignant cases are flagged or referred. On test it answers 87.1% of images
[83.2%, 90.4%], is 84.8% accurate on those, and 94.5% of malignant cases [91.0%, 97.6%]
are flagged malignant or referred to a doctor.

**Who it works for** (`pad_ft_effb0_phoneaug__pad_ufes_20_test__subgroups.json`, from
`eval/subgroups.py`; it first reproduces the confusion matrix above exactly)

- **Skin type cannot be assessed fairly on this data.** Phone-photo test images by
  Fitzpatrick type: I 16, II 142, III 55, IV 5, V–VI 3. Types IV–VI total 8 images, so no
  claim either way is possible for darker skin. Among I–III, malignant recall is 0.917
  [0.75, 1.00] (type I: only 12 malignant cases), 0.935 [0.886, 0.981] and 0.850
  [0.737, 0.949]: the intervals overlap.
- **Skin type was recorded only for some cases, and not at random.** It is present for all
  163 malignant test cases (all biopsied) and missing for 112 of the 135 cases diagnosed by
  expert consensus alone. Comparing "recorded vs unrecorded" mostly compares biopsied vs
  non-biopsied lesions.
- **Biopsy-confirmed pre-cancers look harder (indicative: 25 cases).** Pre-cancer recall is
  0.20 [0.05, 0.36] on histopathology-confirmed cases vs 0.77 [0.68, 0.87] on 71
  expert-consensus cases. Of the 25 biopsied pre-cancers, 18 were called malignant — which
  still refers the person to a doctor — and 2 harmless.
- **Age:** accuracy is 0.742 [0.674, 0.810] for 60–79 and 0.900 [0.820, 0.980] for 80+;
  the intervals do not overlap, but the groups differ in case mix (80+: 30 of 50 malignant)
  and this is one of many slices, so treat it as a lead to check, not a finding. Body sites
  show no difference that survives the intervals. Groups and classes under 30 examples are
  flagged in the file.

**Worse photos** (`robustness__pad_ufes_20_test.json`, from `eval/robustness.py`)

Every phone-photo test image damaged in one way, at three fixed seeded severities; the
deployed model compared with the run trained without phone-capture augmentation, paired on
identical images. Accuracy (malignant recall), severity 3 unless stated:

| Damage | In phone augmentation? | Deployed | No augmentation | Paired difference [95% CI] |
|---|---|---|---|---|
| none | — | 0.811 (0.908) | 0.793 (0.877) | +0.018 [−0.009, 0.045] |
| blur | yes (beyond range) | 0.751 (0.847) | 0.610 (0.663) | +0.141 [0.096, 0.189] |
| low resolution | yes (beyond range) | 0.793 (0.908) | 0.658 (0.718) | +0.135 [0.093, 0.183] |
| JPEG quality 10 | yes (beyond range) | 0.721 (0.779) | 0.655 (0.718) | +0.066 [0.033, 0.099] |
| colour cast ±30% | yes (beyond range) | 0.781 (0.883) | 0.697 (0.761) | +0.084 [0.045, 0.123] |
| dim light (×0.35) | no (both: ±15% brightness jitter) | 0.700 (0.730) | 0.504 (0.417) | +0.195 [0.147, 0.246] |
| over-exposure (×1.8) | no (both: ±15% brightness jitter) | 0.706 (0.847) | 0.670 (0.773) | +0.036 [−0.003, 0.078] |
| sensor noise (σ 30) | no | 0.619 (0.650) | 0.604 (0.638) | +0.015 [−0.015, 0.045] |
| rotation 90° | no (both: flips, ±20° rotation) | 0.826 (0.914) | 0.790 (0.890) | +0.036 [0.006, 0.066] |
| spot further away (×0.45) | no | 0.652 (0.595) | 0.610 (0.509) | +0.042 [0.006, 0.081] |

On clean images the two runs cannot be told apart; under damage, phone-capture
augmentation clearly helps, including on dim light far beyond the mild brightness jitter
both runs were trained with. The deployed
model's weak spots are heavy sensor noise and a spot that fills little of the frame —
malignant recall drops to 0.650 and 0.595 — so the app should ask for a close, well-lit
photo (it does). All severities are in the file.

**Do the heatmaps show what the model uses?** (`pad_ft_effb0_phoneaug__pad_ufes_20_test__gradcam_deletion.json`,
from `eval/gradcam_faithfulness.py`)

Deletion test on the 333 phone-photo test images: rank the 7×7 Grad-CAM cells (its true
resolution at 224 px), replace them in that order with a blurred copy of the image, and
track the predicted type's probability; compare with random orders (5 seeds). Area under
the deletion curve: **0.236** for Grad-CAM vs **0.359** random (paired difference −0.122
[−0.134, −0.111]); Grad-CAM's order drops the probability faster on 92.2% of images. So the
heatmap points at regions the model actually relies on. Whether those regions are the
lesion as a dermatologist would outline it is a separate question, still unmeasured.

**"I don't recognise this image": false alarms under two rules** (`pad_ft_effb0_phoneaug__ood_rule_compare.json`)

On real lesion test photos the original rule flags 12 of 333 phone photos (3.6%) and 242 of
1,656 dermatoscope images (14.6%) as unfamiliar. A gated rule under test — flag only if the
features look unfamiliar **and** no lesion type reaches 50% — flags 2 (0.6%) and 41 (2.5%).
Only false alarms can be measured: how many genuine non-lesion photos each rule catches is
unknown, because there is no labelled set of them, so fewer false alarms may cost catches. **The demo uses
the gated rule** (`demo/inference.py`, since Dec 2026); `eval/ood.py` and the rates quoted
elsewhere describe the original check.

**Known limits.** The phone-photo test set is small and holds few melanomas. The model
recognises eight lesion types only; scars, wounds and rashes are out of scope and there is
no dedicated "not a lesion" detector yet. HAM10000 is predominantly light-skinned.

## What makes this different

See `docs/DIFFERENTIATION.md`. In short: the system this project builds on maximises
accuracy through a four-model ensemble and reports a single number. SpotScope trades that
ensemble for a single lightweight model, measures what the trade actually costs, explains
each prediction, declines to answer when it is not confident, and tells the user what to
do next.

## Ground rules

1. **No number appears anywhere it was not measured.** Results are generated into
   `results/benchmark.json` and read from there — never typed into a paper, a report or
   a UI by hand.
2. **Every reported metric is reproducible** from a script in this repo.
3. **Class-wise metrics always accompany accuracy.** HAM10000 is heavily imbalanced;
   overall accuracy alone is misleading.
4. **Care guidance never prescribes treatment** — no drug names, no dosages. For
   malignant or pre-cancerous predictions, referral leads.

## Layout

```
backend/     inference API and training/evaluation scripts
docs/        design notes, dataset card, decision records
results/     generated metrics and figures
```

---

SpotScope is a screening aid, not a diagnosis. Only a qualified clinician can diagnose a
skin condition.

## Data and attribution

No dataset images are included, apart from small result figures. The ISIC metadata files keep their own terms:
HAM10000 (CC BY-NC, non-commercial) and PAD-UFES-20 (CC BY, Federal University of Espírito
Santo). The SCIN case list is not redistributed here; rebuild it with
`python backend/src/data/scin.py manifest`. Details: `docs/DATASET_CARD.md`.

## Author

[praneethnarne](https://github.com/praneethnarne)
