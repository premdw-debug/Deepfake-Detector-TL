"""The five pages. Each function draws one page; heavy logic lives in analysis/."""
from __future__ import annotations

import gc
import os

import streamlit as st

from analysis.image_analysis import AnalysisError, analyze_image
from analysis.video_analysis import analyze_video
from config.settings import SETTINGS
from preprocessing.face_detector import build_face_detector
from preprocessing.image_processor import load_rgb
from ui.components import disclaimer, render_image_result, render_video_result
from ui.theme import card, hero

TITLE = "DEEPGUARD AI"
SUBTITLE = "AI-Powered Image & Video Authenticity Analyzer"


@st.cache_resource(show_spinner=False)
def _detector():
    from utils.assets import ensure_blazeface
    ensure_blazeface()                     # no-op when the file exists; downloads it on a fresh host
    return build_face_detector("auto")


_LAST_MODEL = {"choice": None}


def low_memory() -> bool:
    """Hosted free tiers have little RAM: DEEPGUARD_LOW_MEMORY=1 keeps only ONE model in memory at a time."""
    return os.getenv("DEEPGUARD_LOW_MEMORY", "0") == "1"


def _model_choices() -> list[str]:
    return ["Primary", "Secondary"] if low_memory() else ["Primary", "Secondary", "Compare both"]


def _evict_models() -> None:
    from models.classifier import get_classifier
    get_classifier.cache_clear()
    gc.collect()


def _load_models(choice: str) -> dict:
    """Load classifiers lazily. First run downloads ~343 MB per model from the Hugging Face Hub."""
    from models.model_loader import load_primary, load_secondary
    if low_memory() and _LAST_MODEL["choice"] not in (None, choice):
        _evict_models()                       # drop the previous model before loading the next one
    _LAST_MODEL["choice"] = choice
    wanted = {"Primary": load_primary, "Secondary": load_secondary}
    if choice != "Compare both":
        wanted = {choice: wanted[choice]}
    return {label: loader() for label, loader in wanted.items()}


def _detector_note() -> None:
    """If the app had to fall back to the OpenCV detector, say why (the benchmark used MediaPipe BlazeFace)."""
    from utils import assets
    reason = getattr(_detector(), "fallback_reason", None)
    if reason:
        extra = f" Download error: {assets.LAST_ERROR}." if assets.LAST_ERROR else ""
        st.caption(f"Face detector note: the OpenCV fallback is in use (MediaPipe unavailable: {reason}).{extra} "
                   "Crops and scores can differ from the benchmark runs.")


def _low_memory_note() -> None:
    if low_memory():
        st.info("This hosted demo runs one model at a time to fit the free server's memory, so \"Compare both\" is off. "
                "The first analysis downloads the model and can take a minute or two.")


def render_home(pages: dict) -> None:
    hero(TITLE, SUBTITLE)
    st.write("Upload a photo and DEEPGUARD AI finds the faces in it and asks pretrained deepfake classifiers "
             "what they think. It reports a *model assessment*, not a verdict of truth.")
    c1, c2, c3 = st.columns(3)
    with c1:
        card("Supported input", f"<ul><li>Images: {', '.join(SETTINGS.image_extensions)} (max {SETTINGS.max_image_mb} MB)</li>"
                                f"<li>Video: {', '.join(SETTINGS.video_extensions)} (max {SETTINGS.max_video_mb} MB, {SETTINGS.max_video_seconds}s)</li></ul>")
    with c2:
        card("How it works", "<ol><li>Validate the upload</li><li>Detect faces (MediaPipe)</li><li>Crop each face</li>"
                             "<li>Classify with a ViT model</li><li>Show scores and a report</li></ol>")
    with c3:
        card("Models", f"<ul><li>Primary: {SETTINGS.primary_model_id.split('/')[1]}</li>"
                       f"<li>Secondary: {SETTINGS.secondary_model_id.split('/')[1]}</li>"
                       "<li>Both: ViT-base, 224x224, Apache-2.0</li></ul>")
    st.write("")
    a, b = st.columns(2)
    a.page_link(pages["image"], label="Start Image Analysis", icon=":material/image:")
    b.page_link(pages["performance"], label="See Model Performance", icon=":material/monitoring:")
    st.write("")
    disclaimer()


def render_image(_pages: dict) -> None:
    hero("Image Analysis", "Upload a photo, detect faces, and get a model assessment per face.")
    _low_memory_note()
    up = st.file_uploader("Upload an image", type=[e.lstrip(".") for e in SETTINGS.image_extensions],
                          help=f"Up to {SETTINGS.max_image_mb} MB. Processed in memory, never saved to disk.")
    choice = st.radio("Model", _model_choices(), horizontal=True,
                      help="The two models were trained on different data and can disagree. Compare both shows that.")
    st.caption("Only upload media you own or have permission to analyse. The file is processed in memory on this "
               "machine and is not stored or sent anywhere. (Models are downloaded from Hugging Face on first use.)")

    if up is None:
        st.info("Upload an image to begin.")
        disclaimer()
        return

    data = up.getvalue()
    key = (up.name, len(data), choice)
    try:
        original = load_rgb(data)
        st.image(original, caption="Original", width=360)
    except Exception:  # corrupted file: validation below gives the friendly message
        original = None

    if st.button("Analyze", type="primary"):
        try:
            with st.spinner("Loading model(s)... the very first run downloads ~343 MB per model."):
                classifiers = _load_models(choice)
            with st.spinner("Analysing..."):
                st.session_state["img_result"] = (key, analyze_image(up.name, data, _detector(), classifiers))
        except AnalysisError as exc:
            st.session_state.pop("img_result", None)
            st.error(str(exc))
        except Exception as exc:  # model download / device problems: say so, do not hide
            st.session_state.pop("img_result", None)
            st.error(f"Could not run the analysis ({type(exc).__name__}). Check your internet connection for the "
                     "first model download and see the terminal for details.")

    stored = st.session_state.get("img_result")
    if stored and stored[0] == key and original is not None:
        render_image_result(stored[1], original)
        _detector_note()
    elif stored:
        st.caption("Settings or file changed - press Analyze again.")
    disclaimer()


def render_video(_pages: dict) -> None:
    hero("Video Analysis", "Sample frames, find faces, classify each, then combine the frame scores.")
    _low_memory_note()
    up = st.file_uploader("Upload a short video", type=[e.lstrip(".") for e in SETTINGS.video_extensions],
                          help=f"Up to {SETTINGS.max_video_mb} MB and {SETTINGS.max_video_seconds}s. "
                               "Processed on this machine; the temporary copy is deleted right after analysis.")
    c1, c2, c3 = st.columns(3)
    choice = c1.radio("Model", _model_choices(), help="Compare both shows where they disagree (not offered on low-memory hosts).")
    every = c2.slider("Sample one frame every (seconds)", 0.5, 5.0, float(SETTINGS.sample_every_n_seconds), 0.5)
    cap_n = c3.slider("Max frames to analyse", 3, SETTINGS.max_sampled_frames, SETTINGS.max_sampled_frames)
    st.caption("Only upload media you own or have permission to analyse. Not every frame is analysed: that keeps it "
               "fast, and more frames is not automatically better evidence because neighbouring frames look alike.")

    if up is None:
        st.info("Upload a video to begin.")
        disclaimer()
        return

    data = up.getvalue()
    key = (up.name, len(data), choice, every, cap_n)
    try:
        st.video(data)
    except Exception:
        st.caption("Preview is not available for this file type; analysis may still work.")

    if st.button("Analyze video", type="primary"):
        try:
            with st.spinner("Loading model(s)... the very first run downloads ~343 MB per model."):
                classifiers = _load_models(choice)
            bar = st.progress(0.0, text="Analysing frames...")
            result = analyze_video(up.name, data, _detector(), classifiers, every_n_seconds=every, max_frames=cap_n,
                                   progress=lambda done, total: bar.progress(done / max(total, 1),
                                                                             text=f"Analysing frame {done} of {total}"))
            bar.empty()
            st.session_state["vid_result"] = (key, result)
        except AnalysisError as exc:
            st.session_state.pop("vid_result", None)
            st.error(str(exc))
        except Exception as exc:
            st.session_state.pop("vid_result", None)
            st.error(f"Could not run the analysis ({type(exc).__name__}). Check your internet connection for the "
                     "first model download and see the terminal for details.")

    stored = st.session_state.get("vid_result")
    if stored and stored[0] == key:
        render_video_result(stored[1])
        _detector_note()
    elif stored:
        st.caption("Settings or file changed - press Analyze video again.")
    disclaimer()


def _results_dir():
    import os
    from pathlib import Path
    return Path(os.getenv("DEEPGUARD_RESULTS_DIR", Path(__file__).resolve().parent.parent / "results"))


def _pct(v) -> str:
    return "n/a" if v is None else f"{v:.1%}"


def render_performance(_pages: dict) -> None:
    import json
    hero("Model Performance", "Measured metrics only. Nothing here is estimated.")
    found = []
    for f in sorted(_results_dir().glob("*/metrics.json")):
        try:
            found.append((f.parent, json.loads(f.read_text())))
        except (OSError, ValueError):
            st.error(f"Could not read {f.parent.name}/metrics.json")
    if not found:
        st.warning("No benchmark evaluation has been run yet, so there are no accuracy, precision, recall, F1 or "
                   "confusion-matrix numbers to show. Run scripts/evaluate.py on a labelled dataset and the measured "
                   "results will appear here.")
        st.markdown("**What has been checked so far:** the pipeline loads both models, maps labels by name, and runs "
                    "on Apple Silicon (MPS). On a handful of genuine sample photos the two models gave very different "
                    "answers - a sanity check, not an accuracy measurement.")
    for folder, res in found:
        m, d, mod = res["test_metrics"], res["dataset"], res["model"]
        st.markdown(f"### {mod['label'].title()} model - `{mod['model_id']}`")
        st.caption(f"Dataset: {d['name']} - source: {d['source']} - licence: {d['license']} - "
                   f"evaluated {res['generated_utc']}")
        st.markdown(f"**Test set:** {m['n']} images ({m['n_real']} real, {m['n_fake']} fake) from "
                    f"{res['groups_in_test']} source groups. Threshold {m['threshold']:.3f} - {res['threshold_mode']}. "
                    f"{res['test_images_skipped']} test image(s) skipped (no face found or unreadable).")
        c = st.columns(5)
        c[0].metric("Accuracy", _pct(m["accuracy"]))
        c[1].metric("Precision", _pct(m["precision"]))
        c[2].metric("Recall", _pct(m["recall"]))
        c[3].metric("F1-score", _pct(m["f1"]))
        c[4].metric("ROC-AUC", "n/a" if m["roc_auc"] is None else f"{m['roc_auc']:.3f}")
        i1, i2 = st.columns(2)
        if (folder / "confusion_matrix.png").exists():
            i1.image(str(folder / "confusion_matrix.png"), width="stretch")
        if (folder / "roc_curve.png").exists():
            i2.image(str(folder / "roc_curve.png"), width="stretch")
        b = res["provisional_bands"]
        st.markdown(f"With the provisional bands ({b['low']} / {b['high']}), {_pct(b['share_inconclusive'])} of test images "
                    f"are left Inconclusive; accuracy on the rest is {_pct(b['accuracy_on_decided'])}.")
        if d.get("notes"):
            st.caption(f"Dataset notes: {d['notes']}")
        st.markdown('<div class="dg-note">' + " ".join(res["caveats"]) + "</div>", unsafe_allow_html=True)
        st.write("")
    st.markdown("**Known limits of detectors like these:** unseen generation methods, compression, low resolution, "
                "lighting changes, unusual face angles, and data unlike their training set.")
    disclaimer()


def render_about(_pages: dict) -> None:
    hero("About Project", "Deepfake Detection (Image & Video Analyzer) - Tinkering Lab, IIT Roorkee")
    st.markdown(
        "**Description.** A 4-week student project that detects faces in images (and later videos) and runs "
        "pretrained deepfake classifiers on them. It is a learning project and is not an official Tinkering Lab "
        "or IIT Roorkee product.\n\n"
        "**Architecture.** Upload -> validation -> face detection (MediaPipe BlazeFace, OpenCV Haar fallback) -> "
        "padded face crops -> ViT classifier -> score bands -> visualisation and report.\n\n"
        "**Technologies.** Python, PyTorch, Hugging Face Transformers, OpenCV, MediaPipe, NumPy, Pillow, "
        "Streamlit, Plotly, pytest.\n\n"
        f"**Models.** `{SETTINGS.primary_model_id}` and `{SETTINGS.secondary_model_id}` (both Apache-2.0), pinned "
        "to the exact Hub revisions whose configs were inspected. Labels are mapped by name, never by index.\n\n"
        "**Methodology and limits.** Scores are uncalibrated softmax outputs and the verdict bands are provisional "
        "until tuned on labelled data. A detector can be wrong; see the disclaimer below.\n\n"
        "**Privacy.** Uploads are handled in memory and not saved or logged by this app.\n\n"
        "**Acknowledgements.** Model authors on Hugging Face, the MediaPipe, OpenCV, PyTorch and Streamlit projects.")
    disclaimer()
