# Slide notes: what we built and what we found

Plain-language summary for the slides and the printed report. Every number is in `docs/REPORT_DRAFT.md` (generated from `results/eval/*.json`); figures are in `results/figures/slide_*.png` (made by `backend/src/docs_gen/slide_figures.py`).

## One sentence
SpotScope is a research prototype that looks at a phone photo of a skin spot and answers harmless, not sure, or possibly dangerous, and says "ask a doctor" when it is not confident. It is not a diagnosis tool.

## How it works (slide 1)
1. Learn from a large set of dermatoscope photos (HAM10000, 10,015 images).
2. Fine-tune on phone-style photos (PAD-UFES-20, 2,298 images) with simulated blur, colour and exposure changes.
3. Calibrate the confidence on held-out data and pick a threshold below which the model declines and refers.
4. Show a heat map of where the model looked (Grad-CAM).

## Headline results (slide 2: `slide_models.png`)
- About 81% correct on 333 unseen phone photos (95% CI roughly 77-85%); it catches about 91% of the dangerous ones.
- Larger or different networks (B2, B3, ResNet18, 320 px images) land at 79-84%: the differences are within noise, so we kept the small, fast model (4 million parameters, about 4 ms on CPU as ONNX).
- A dermatoscope-only model drops to 45% on phone photos, which is why phone-style training matters.

## Safety (slide 3: `slide_safety.png`)
- At the deployed setting the model sends about 13% of images to a clinician and catches 94.5% of malignant cases.
- Raising safety to 97.5% malignant cases caught sends about 28% of images to a clinician. This is a trade-off between missed cases and clinic workload, chosen on validation data.

## Fairness (slide 4: `slide_skin_tone.png`)
- On a different dataset (Fitzpatrick17k) the model catches 78-80% of malignant cases on skin types I-II but 55-61% on types III-V (type VI has only 17 images). Darker skin is under-represented in the training data (PAD-UFES-20 has very few dark-skin images).
- We report this as a limitation, not a solved problem.

## What did not work (slide 5)
Honest negative results are part of the work:
- Lesion crops, distilling into a smaller model, pretraining on 400,000 ISIC 2024 images, bigger images, ensembles and phone-style tweaks for the rash/bite/infection model: none beat the plain recipe.
- Shrinking the model to 8-bit integers: dynamic version broke it (23% accuracy); the best static version keeps malignant recall but loses about 5 points of accuracy.
- The "not a skin spot" check flags only 18% of random texture photos; do not rely on it.

## Checks we ran (slide 6)
- Repeated training with different random seeds (80 +/- 1%) and 5-fold cross-validation (80 +/- 2%): the result is stable.
- Splits are by patient, so the same lesion is never in both training and testing.
- Grad-CAM points at the lesion more than chance (78% of images; deletion test passes in 92%).

## Limits to say out loud (slide 7)
Small test set (333 photos); one phone dataset from one country; few dark-skin images; not clinically validated; no authentication on the demo service; research use only (HAM10000 and ISIC data are non-commercial).
