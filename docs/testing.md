# Test guide (88 tests collected)

Run: `pytest -q`. Add `-rs` to see why anything was skipped. Start of a normal run (without `-q`) prints what is
installed, e.g.:
```
optional dependencies: transformers=5.27.0, mediapipe=0.10.33, huggingface_hub=2.6.0, torch=2.15.0
assets: blazeface=face_detection_short_range_legacy.tflite, haar=present, sample images=11
```
Read that header first. It usually explains the result.

## Three different reasons a test does not give a normal pass

| Situation | What you see | What it means | What to do |
|---|---|---|---|
| **Missing dependency** | `SKIPPED ... MISSING DEPENDENCY: 'transformers' is not installed` | An optional Python package is absent, so tests that need it cannot run | `pip install -r requirements.txt`, then rerun |
| **Missing model asset** | `SKIPPED ... MISSING ASSET: BlazeFace model` or `... sample image ...` | A data/model file is absent (BlazeFace `.tflite`, Haar XML, `sample_data/` photos) | `python scripts/download_assets.py`; for sample photos use the ZIP or add your own |
| **Opt-in test** | `SKIPPED ... OPT-IN: set RUN_REAL_MODEL=1` | Needs internet and ~343 MB per model; off by default | `RUN_REAL_MODEL=1 pytest -q -m real_model` |
| **Actual implementation failure** | `FAILED` or `ERROR` | The code (or your environment's Python/torch/numpy) behaves differently than the test expects | **Never skipped on purpose.** Paste the full output |

A skip is **not** a pass: it means that part was not checked on this machine. Only `passed` counts as checked.

### Rules the tests follow
- Tests that need an optional package or asset **skip with a labelled reason**; they never error out because of it.
- Tests whose purpose is **error handling when something is missing** are **never skipped**, and pass whether or not the
  package/asset is installed. Examples: asset missing -> `FileNotFoundError` even when mediapipe is not installed;
  mediapipe not installed -> a clear `ImportError`; `auto` detector falls back to OpenCV.
- Real implementation failures are not hidden: a bug in the code shows as `FAILED`.

## What each file covers
| File | Tests | What it checks | Needs |
|---|---|---|---|
| `test_validation.py` | 5 | upload checks | nothing |
| `test_preprocessing.py` | 9 | RGB conversion, EXIF rotation, box padding/clipping, score wording | nothing |
| `test_device.py` | 6 | CUDA > MPS > CPU order (simulated), plus 1 real device check | torch |
| `test_classifier.py` | 15 | label mapping from real configs; error when transformers missing; random-weight wiring; stub model; 4 real-weight tests | wiring/stub: transformers. Real-weight: transformers + Hub + opt-in |
| `test_face_detection.py` | 53 | 24 behaviour tests on **both** detectors, 2 documented-limitation tests, 1 duplicate-merge test, 6 error-handling tests | OpenCV half: sample photos + Haar XML. MediaPipe half: mediapipe + BlazeFace file |

Test kinds: **real** (real photos, real config files), **simulated** (fake CUDA/MPS, missing packages via `sys.modules`),
**random-weight wiring** (proves the code path runs, predictions meaningless), **run-it-yourself** (real weights, Apple Silicon).

## Measured results by environment (Linux x86_64 sandbox, CPU, Python 3.12.3)
| Environment | Result |
|---|---|
| A. Everything installed | 84 passed, 4 skipped, 0 failed (the 4 are the opt-in real-weight tests) |
| B. `transformers` and `mediapipe` really uninstalled (like your environment) | 58 passed, 30 skipped, 0 failed, 0 errors. Skips: 3 transformers, 23 mediapipe, 4 opt-in |
| C. Packages installed, BlazeFace file and `sample_data/` removed | 39 passed, 49 skipped, 0 failed |
| Old tests in B (before this fix) | 52 passed, 4 failed, 23 errors, 4 skipped (matches your report) |

Not measured: any run on macOS / Apple Silicon, and any run with real pretrained weights.
