# Model card: SpotScope skin-spot triage

Numbers below are copied from `results/eval/*.json`; see `docs/RESULTS_2026-12.md` for the full generated tables. This is a research prototype, not a medical device, and gives no diagnosis.

## Models
| | Deployed phone model | Dermatoscope model |
|---|---|---|
| Run | `pad_ft_effb0_phoneaug` | `ham_effb0_colab` |
| Architecture | EfficientNet-B0 (ImageNet init) | EfficientNet-B0 (ImageNet init) |
| Training data | HAM10000 pre-train, fine-tuned on PAD-UFES-20 train with phone-style augmentation | HAM10000 train |
| Task | 3-way triage: benign / indeterminate / malignant | same, collapsed from 7 lesion types |
| Intended input | Phone photo of one skin spot, in focus, well lit | Dermatoscope image |

## Measured performance (held-out test sets)
| Model | Test set | n | Accuracy | Macro F1 | Malignant recall |
|---|---|---|---|---|---|
| Phone | PAD-UFES-20 test (patient-grouped) | 333 | 0.811 | 0.801 | 0.908 |
| Dermatoscope | HAM10000 test | 1656 | 0.872 | 0.621 | 0.700 |

Seed variance for the phone recipe (3 extra seeds): accuracy 0.801 ± 0.006, malignant recall 0.881 ± 0.035. Five-fold patient-grouped CV: accuracy 0.800 ± 0.016, macro F1 0.794 ± 0.013, malignant recall 0.881 ± 0.013. Bootstrap CIs are in the result JSONs.

## Known limits
- Trained and tested on one phone dataset from one country; skin tones IV-VI are rare in test (8 images in PAD-UFES-20), so darker-skin performance is not established. On Fitzpatrick17k (different domain, 1,043 reachable images) malignant recall is 0.80 for type I, 0.78 for II, 0.60-0.61 for III-IV and 0.55 for V; type VI has only 22 images. The Level 1 group model shows no accuracy drop on darker SCIN images, but those buckets are small (57 and 31 images).
- Safety trade-off (thresholds fitted on validation): declining when unsure at the 0.76 threshold catches 97.5% of malignant test cases and refers 27.9% of all images; the deployed 0.64 threshold catches 94.5% and refers 12.9%.
- Not a non-skin detector: on 600 texture photos the gated "unfamiliar" rule flags 18% and 74% still get an answer.
- No authentication or rate limiting on the HTTP service; run it behind a gateway.
- The dermatoscope model degrades sharply on phone photos; the phone model is the one to use for phone input.
- "Indeterminate" has the lowest recall (0.625 phone); treat it as "needs a clinician".
- Out-of-distribution images (not a skin spot) are flagged only by the OOD check, which is imperfect (`results/eval/*__ood.json`).
- Calibration is imperfect (test ECE 0.054 after temperature scaling).
- Image-quality gate rejects 2.7% of clean test photos in the wide variant; blurred or dim photos lower accuracy.

## Not for
Diagnosis, screening decisions without clinician review, children, mucosal or nail lesions, or any population not represented in the training data.

## Licences
HAM10000 (CC BY-NC-SA 4.0), PAD-UFES-20 (CC BY 4.0), SCIN (see `docs/DATASET_CARD.md`). Non-commercial research use only where the data licence says so.
