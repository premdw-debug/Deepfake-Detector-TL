# Methodology (living document)

## 1. Model verification (done before integration)
Files below were read from the Hub at the pinned commits (see `config/settings.py`).

| | Primary | Secondary |
|---|---|---|
| Repo | `prithivMLmods/Deep-Fake-Detector-v2-Model` | `dima806/deepfake_vs_real_image_detection` |
| Pinned commit | `3a99ae26...` | `29e4cf9e...` |
| Architecture | ViT-Base patch16, 224x224, 12 layers (`ViTForImageClassification`), base `google/vit-base-patch16-in21k` | same architecture, base `google/vit-base-patch16-224-in21k` |
| `id2label` | `0: Realism, 1: Deepfake` | `0: Real, 1: Fake` |
| Preprocessing | resize 224x224 (bilinear, `resample: 2`), rescale 1/255, normalise mean=std=0.5 | identical |
| Weights | `model.safetensors`, 343 MB (~86M params, F32) | same size |
| Licence | Apache-2.0 | Apache-2.0 |
| Reported by author | 92.12% (own 56k-image test split) | 99.27% (own 76k-image split) |

Not yet verified by us: the exact data each model was trained on, and how either performs on our benchmark.
Those author numbers are NOT our results.

### Why the secondary model is kept (and when it will be dropped)
Both are the same architecture, so a comparison tests *training data and recipe*, not architecture.
It is useful only if (a) it loads and runs on real inference here, and (b) it adds information:
on our Week 3 evaluation subset we will check whether the two models disagree on a meaningful number of
samples. **If it does not add information, or its author-warned dataset age (about 3 years) makes it
unhelpful, we drop it** instead of keeping a second model for show.

### Label order is not safe to assume
The `dima806` fine-tuned copy seen on the Hub has `Fake=0, Real=1`, while the original has `Real=0, Fake=1`.
`models/classifier.py` resolves real/fake by label NAME and raises `LabelMappingError` if ambiguous.

### Other findings
- Both repos also contain `training_args.bin` (a pickle). We never load it. The loader forces `use_safetensors=True`.
- Both repos are 1-4 GB because they contain `checkpoint-*` folders; `from_pretrained` downloads only the ~343 MB root weights.
- Transformers 5.x: `AutoImageProcessor` loads the PIL-based `ViTImageProcessorPil` when torchvision is absent.
  If torchvision is installed it would use a torchvision-based processor, whose resize can differ slightly. We do not install torchvision for that reason.

## 2. What the score means (and does not)
`p_fake` = softmax over the model's two logits, picked at the "fake" index. Softmax scores:
- are **not calibrated probabilities** (0.97 does not mean "97% likely fake");
- are often over-confident, especially on images unlike the training data (other generators, compression, low resolution);
- depend on the class balance of the training set, which our real-world uploads will not match.

### Reporting band (provisional)
`uncertain_low=0.35`, `uncertain_high=0.65` in `config/settings.py` are **arbitrary placeholders** for wording only
("Real-looking" / "Inconclusive" / "AI-manipulated"). They are not derived from data.
Plan (Week 3): run the models on a labelled validation split, pick thresholds there (never on the test split),
report precision/recall at those thresholds, and show a reliability curve to check calibration.
Until then the UI shows the raw score labelled "uncalibrated".

## 3. Face detection (measured on 11 real images, Linux CPU sandbox)
Images: 6 single-face photos, 1 two-person photo, 1 small-face sports photo, 3 no-face images (a cat, a coffee cup, noise).
Counts are what each detector returned; correctness was judged by looking at annotated outputs.

| Image | MediaPipe | OpenCV Haar |
|---|---|---|
| 6 single-face photos | 1 each | 1 each |
| two_people.jpg | 2 | 2 |
| 3 no-face images | 0 | 0 |
| messi5.jpg (small ~54px face looking down) | **0 (miss)** | 1 (correct) |
| 3-face composite (synthetic, 3 real faces side by side) | 3 (after tiling fix) | 3 |
| 128px, blurred, JPEG quality 10 | **0 (miss)** | 1 |
| lena at 96...2400 px | 1 at every size | 1 at every size |

Findings and limitations
- **BlazeFace short-range looks at a ~128x128 version of the image**, so faces in wide group photos become tiny. Before the fix, MediaPipe found 1 of 3 faces in the composite. `MediaPipeFaceDetector` now also scans overlapping square tiles of wide/tall images and removes duplicate boxes. This is a fix we made, not a MediaPipe feature.
- **MediaPipe misses small, down-looking or heavily degraded faces** that Haar still finds. Lowering its confidence from 0.5 to 0.3 did not help on messi5: the real face appeared at 0.30 among five false boxes.
- **Haar** at OpenCV's default strictness (`minNeighbors=5`) flagged a hand and a background region as faces on one image. `minNeighbors=9` removed them, but this was tuned on the same small set; it may miss hard faces. Haar also gives no confidence score.
- 11 images is a smoke test, not a benchmark. We have not measured false-negative rates, profile/occluded faces, or multi-face crowds at scale.
- Possible later option (not built): run MediaPipe first and fall back to Haar when it finds nothing.

BlazeFace file provenance
- Preferred: `blaze_face_short_range.tflite` from Google's MediaPipe model bucket. **Not downloaded or verified by me** (the bucket was unreachable from my sandbox).
- What I actually tested: `face_detection_short_range.tflite` (229,714 bytes, SHA-256 `bbff11ce...eca8`) extracted from the official `mediapipe==0.10.18` wheel. It loads in the `mediapipe 0.10.33` Tasks API and produced the results above. I believe it is the same short-range BlazeFace family, but I cannot prove the two files have identical weights.
- `scripts/download_assets.py` tries the bucket first and falls back to the wheel (with a hash check). On your Mac, tell me which one you got.
- `yunet.onnx` (an OpenCV YuNet detector) was removed: the download from GitHub gave a 131-byte Git-LFS pointer, not a model, and nothing in the code used it. It could be a future higher-quality detector, but it is not part of this project now.
- `mediapipe 0.10.33` has no `mp.solutions`; the Tasks API is used. A detector object printed a harmless error at interpreter exit in my tests; `close()` avoids it.
- `MediaPipeFaceDetector` checks the model file **before** importing mediapipe, so a missing asset is always a `FileNotFoundError`, and a missing package a clear `ImportError`.
