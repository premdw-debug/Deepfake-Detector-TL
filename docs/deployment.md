# Deployment notes

**Status: NOT deployed yet.** Nothing below has been run on a hosting service; it is a checklist plus the known risks.

## Options (limits checked against the providers' docs on 15 Dec 2026)
| | Streamlit Community Cloud | Hugging Face Spaces |
|---|---|---|
| Cost | Free | CPU Basic hardware is free, but the docs disagree on whether creating a compute Space needs a paid plan: check at huggingface.co/new-space |
| Resources | about 2.7 GB RAM max and 2 CPU cores per app (docs figure from Feb 2024, "may change at any time") | 2 vCPU, 16 GB RAM on CPU Basic |
| Deploys from | a GitHub repo and branch | a Space git repo (or a Docker Space) |
| Idle behaviour | sleeps after 12 h without traffic | sleeps when unused |

Two ViT-base models are about 343 MB each on disk. In memory, PyTorch plus one model plus MediaPipe/OpenCV is likely
well over 1 GB, and two models more. These are estimates, not measurements. That is why `DEEPGUARD_LOW_MEMORY=1`
exists: it hides "Compare both" and keeps only one model in memory at a time.

## Recommended path: Streamlit Community Cloud from your fork
1. Push this project to your fork (not to the mentor's repo) on your feature branch. `data/`, `.venv/` and `sample_data/` must not be pushed.
2. Go to share.streamlit.io, sign in with GitHub, **Create app**.
3. Repository: your fork. Branch: your feature branch. Main file path: `app.py`.
4. **Advanced settings**: Python 3.12; Secrets: `DEEPGUARD_LOW_MEMORY = "1"` (top-level secrets become environment variables).
5. Deploy and read the build log. `packages.txt` installs the system libraries OpenCV needs (`libgl1`, `libglib2.0-0`).
6. Open the app and run one image first (the first analysis downloads the model, which can take a minute or two). Do this before any demo.

## Known risks (not yet tested)
- **PyTorch wheel size.** The default Linux `torch` wheel pulls large CUDA packages. If the build is slow or runs out of disk, put
  `--extra-index-url https://download.pytorch.org/whl/cpu` as the first line of `requirements.txt` (not verified for the torch version pinned in `constraints-tested.txt`).
- **Versions differ from the tested ones.** Streamlit Cloud installs from `requirements.txt` only and ignores `constraints-tested.txt`.
- **Memory.** If the app shows "Oh no" or restarts, it ran out of memory: use Primary only, or deploy elsewhere.
- **System libraries.** If the log complains about `libGL` or `libgthread`, adjust `packages.txt` to match the host image.
- **Face-detector file.** The MediaPipe `.tflite` file is git-ignored, so on a fresh host the app downloads it on first start (`utils/assets.py`). If that fails it falls back to the OpenCV Haar detector, which is not the detector the benchmark used; the page shows which detector ran.
- **Cold starts.** After a sleep the model may need to be loaded (and possibly downloaded) again.
- **Public app.** Anyone with the link can upload media. The app does not store uploads, but only share the link for demos with permitted media.

## If deployment is not possible
Run locally (`streamlit run app.py`), record the demo video from the local app, include screenshots, and say so honestly in the README.
