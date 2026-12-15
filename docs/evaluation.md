# Evaluation procedure

Nothing in this project reports accuracy unless `scripts/evaluate.py` actually measured it. Results are written to
`results/<model>/` (`metrics.json`, `predictions.csv`, `confusion_matrix.png`, `roc_curve.png`) and the
Model Performance page shows only what those files contain.

## Rules the code enforces
- **Positive class = fake.** Precision, recall and F1 are about catching fakes.
- **Metrics come from the `test` split only.** The threshold is 0.5 unless `--tune-threshold` is used, in which
  case it is chosen on the `val` split (Youden J, midpoint candidates) and applied unchanged to `test`.
- **No leakage.** Every `group` (one source video, one person) must live in exactly one split. The scripts refuse
  to run otherwise. `scripts/extract_frames.py` assigns whole videos to splits, never single frames.
- **Skipped images are counted.** Images with no detected face (or unreadable) are excluded from the metrics and
  reported, because dropping them can flatter the numbers.
- **Not calibrated.** Scores are softmax outputs; calibration is not evaluated. The Real/Inconclusive/AI-manipulated
  bands stay provisional until chosen on validation data.

## Before using a dataset
1. Check its licence and terms (FaceForensics++ and Celeb-DF need an access request; do not redistribute them).
2. Check whether it overlaps with a model's own training data (see the model cards). Evaluating a model on its
   training data inflates the result.
3. Record dataset name, source and licence (the CLI requires them).

## Commands
```bash
# images already organised in a manifest (path,label,group,split):
python scripts/evaluate.py --manifest data/manifest.csv --root data --model primary \
   --dataset-name "<name>" --dataset-source "<url>" --dataset-license "<licence>"
# videos: first turn them into frames + a manifest (whole videos go to val or test)
python scripts/extract_frames.py --videos videos --out data --frames-per-video 8 --val-fraction 0.3
# pre-cropped face images: add --no-detect.  Threshold tuning on val: add --tune-threshold
```

## Results
<!-- RESULTS:START -->
| Dataset | Model | Test images | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | TN/FP/FN/TP | Run date |
|---|---|---|---|---|---|---|---|---|---|---|
| hardfakevsrealfaces (Kaggle) | primary | 1289 (589R/700F) | 0.50 | 72.9% | 82.6% | 63.6% | 71.8% | 0.838 | 495/94/255/445 | 2026-12-15 |
| hardfakevsrealfaces (Kaggle) | secondary | 1289 (589R/700F) | 0.50 | 30.2% | 38.5% | 47.7% | 42.6% | 0.227 | 55/534/366/334 | 2026-12-15 |
| Sowaiba01/Deepfake (~1000 pairs, seed 42) | primary | 1402 (701R/701F) | 0.50 | 52.4% | 55.2% | 25.5% | 34.9% | 0.536 | 556/145/522/179 | 2026-12-15 |
| Sowaiba01/Deepfake (~1000 pairs, seed 42) | secondary | 1402 (701R/701F) | 0.50 | 49.8% | 49.9% | 84.5% | 62.7% | 0.494 | 106/595/109/592 | 2026-12-15 |

Positive class = fake. Fixed threshold 0.5, no tuning. Scores are uncalibrated.

**What these numbers do and do not show** (as of the run date above)

- The primary model separates StyleGAN2 portraits from Unsplash faces moderately well, but is close to chance on
  InsightFace face-swaps. The secondary model is at or below chance on both sets.
- A ROC-AUC below 0.5 means the model scored the real photos as *more* fake than the fakes on that dataset. Labels are
  mapped by name from each model's config (and unit-tested), and flipping them would not rescue the second dataset,
  so this looks like poor generalisation (the secondary model's card itself warns about concept drift), not a mapping bug.
- Tuning the threshold on a validation split did not rescue either model (see `results_tuned/` if present).
- Each dataset contains ONE generator family, so these numbers do not describe deepfake detection in general.
- hardfakevsrealfaces: real faces are tight OpenCV crops while fakes are full portraits, so a model may partly use
  framing rather than manipulation traces. Sowaiba01/Deepfake: the source of its real photos is not stated and looks
  like FFHQ; the primary model's training data is not named, so overlap cannot be excluded.
- Test sets have roughly 1,300-1,400 images, so accuracy is uncertain by about 2-3 percentage points.
- Conclusion: pretrained Hub detectors should not be trusted outside the data they were trained on. In this app a
  score is weak evidence, never proof.
<!-- RESULTS:END -->

