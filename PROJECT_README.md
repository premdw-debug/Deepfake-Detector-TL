# DEEPGUARD AI - Deepfake Detection (Image & Video Analyzer)

Tinkering Lab, IIT Roorkee - 4-week project.

> This application provides an AI-based assessment of media authenticity. Its predictions may be incorrect and should not be treated as definitive proof that media is real or manipulated.

## Status
| Feature | State |
|---|---|
| Input validation (images and videos) | Done, tested |
| Face detection: MediaPipe + OpenCV Haar fallback, padding, crops, tiling for wide images | Done, tested on real images |
| Device selection CUDA > MPS > CPU with CPU fallback | Done; real MPS run verified on an M4 Mac (verification report, 14 Dec 2026) |
| Classifier wrapper (label resolution by name, softmax, caching) | Done; real pretrained inference verified on the M4 Mac for both models |
| Streamlit image analysis page (single / compare models, report download) | Done; page logic tested, **not yet visually checked in a browser by me** |
| Video analysis (frame sampling, per-frame faces and scores, median aggregation, timeline, reports) | Done; tested on generated videos with a **fake** classifier. **Not yet run with real weights on a real video** |
| Benchmark evaluation (accuracy, precision, recall, F1, confusion matrix) | Done on two small datasets; see Evaluation results below (weak generalisation found) |
| Deployment, screenshots, demo script | Pending |

## Setup on a Mac (Apple Silicon), clean Python 3.12 environment
```bash
# 1. Python 3.12 (skip if `python3.12 --version` already works)
brew install python@3.12

# 2. Environment
cd deepfake-detection
python3.12 -m venv .venv
source .venv/bin/activate
python --version                         # must say 3.12.x
pip install --upgrade pip

# 3. Dependencies (pinned to the versions I tested on Linux; see constraints-tested.txt)
pip install -r requirements.txt -c constraints-tested.txt
#   If pip reports a conflict, retry without "-c constraints-tested.txt" and paste me the error.

# 4. Detector assets (small): Haar XML + BlazeFace
python scripts/download_assets.py
```
Do not also install `opencv-python` or `opencv-python-headless`: MediaPipe depends on `opencv-contrib-python`, and two OpenCV packages conflict.
PyTorch 2.15 for Apple Silicon needs macOS 14+ (the wheel is tagged `macosx_14_0_arm64`). Your M4 Air ships with newer.

## Required model assets
| Asset | Size | How |
|---|---|---|
| Haar cascade XML | 0.9 MB | In the zip; `download_assets.py` re-fetches if missing |
| BlazeFace `.tflite` | ~0.2 MB | `python scripts/download_assets.py` |
| ViT deepfake models (2) | ~343 MB each | Downloaded automatically on first use into the Hugging Face cache (`~/.cache/huggingface`), pinned to the exact commits in `config/settings.py` |

## Evaluation results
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

## Run the app

```bash
source .venv/bin/activate
streamlit run app.py
```

Open the Image Analysis page, upload a photo, choose Primary / Secondary / Compare both, press **Analyze**.
The first run downloads about 343 MB per model from the Hugging Face Hub (needs internet once; cached afterwards).
The Video Analysis page works the same way (upload, choose model and sampling, press Analyze video). The Model Performance page stays empty until the Week 3 evaluation has real numbers, and it says so.

## Deployment
Not deployed yet. Steps, limits and known risks are in [docs/deployment.md](docs/deployment.md). For low-memory hosts set the
environment variable `DEEPGUARD_LOW_MEMORY=1` (one model at a time, no "Compare both").

## Run the tests
```bash
pytest -q                                 # offline suite
python scripts/verify_model.py            # checks pinned Hub configs; prints PASS/FAIL per check
python scripts/verify_model.py --weights  # downloads weights, runs REAL inference on a few photos
RUN_REAL_MODEL=1 pytest -q -m real_model  # the 4 real-weight tests
```
Expected: `pytest -q` collects **88 tests**. In my Linux sandbox with everything installed: **84 passed, 4 skipped** (the 4 are the opt-in real-weight tests). With `transformers` and `mediapipe` uninstalled: 58 passed, 30 skipped, 0 failed. A skip is not a pass: run `pytest -q -rs` to see why. Skips are labelled MISSING DEPENDENCY, MISSING ASSET or OPT-IN; only FAILED/ERROR means a real problem. Not yet measured on a Mac. See `docs/testing.md`.

## Analyze an image (command line)
```bash
python scripts/analyze_image.py path/to/photo.jpg --save-annotated out.jpg
python scripts/analyze_image.py photo.jpg --model secondary --detector opencv
DEEPGUARD_DEVICE=cpu python scripts/analyze_image.py photo.jpg      # force a device: cuda | mps | cpu
python scripts/compare_detectors.py sample_data --save-dir out/     # MediaPipe vs Haar
```
Output shows the number of faces, the device used, and for each face a model score for "fake" labelled **uncalibrated**, plus a wording band (Real-looking / Inconclusive / AI-manipulated).

## Known limitations
- A model score is a softmax output, **not a calibrated probability**, and the wording-band thresholds are provisional placeholders (`docs/methodology.md`).
- Both models come with author-reported accuracy on their own datasets. We have measured nothing ourselves yet.
- Detection: MediaPipe misses small, down-looking or heavily degraded faces; Haar is more false-positive prone (see the measured table in `docs/methodology.md`).
- Real-model inference and Apple Silicon behaviour have not been run by me.
- `sample_data/` contains photos of real public figures for local detector testing only. It is git-ignored; do not publish it.

Docs: `docs/methodology.md` (model verification, detector measurements), `docs/testing.md` (test guide).
