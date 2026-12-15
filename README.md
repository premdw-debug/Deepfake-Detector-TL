# Deepfake Detector

## Installation

Clone the repository:

```bash
git clone https://github.com/priyanshi-717/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
```

Install dependencies:

```bash
pip install -r requirements.txt
```



### 📖 Detailed Description

AI-generated faces and deepfake videos are everywhere today. In this project, you will build a **Deepfake Detection Web App** that takes an image or short video, extracts faces frame-by-frame, and predicts whether the media is **Real or AI-Manipulated**, highlighting suspicious confidence scores.

**1st-Year Friendly Approach:** You do **not** need to train massive Vision Transformers from scratch! You will start by learning how face detection and pre-trained deep learning models work (using HuggingFace / PyTorch), build an end-to-end **Streamlit or Gradio web app**, and then optionally fine-tune or compare two models in Week 3.

### 🎯 Pre-requisites & What You’ll Learn

- **Pre-requisites:** Basic Python. Curiosity about AI & Computer Vision—all ML/PyTorch basics are covered in Week 1!
- **What You’ll Learn:** Video/image processing with OpenCV, face cropping (MediaPipe/MTCNN), using pre-trained CNN/ViT deepfake classifiers from HuggingFace, evaluating accuracy/false positives, and deploying an interactive AI demo.
### 📅 4-Week Roadmap (Learn + Build)

- **Week 1 — Python CV & ML Foundations (Learn)**
    - Set up Python, Google Colab (free GPU!), OpenCV, and PyTorch/HuggingFace `transformers`.
    - Learn how images are represented as tensors and how CNNs / Vision Transformers classify images.
    - *Milestone:* Load a sample video, extract frames, and crop faces automatically using OpenCV/MediaPipe.
- **Week 2 — Pre-Trained Detector MVP (Core MVP)**
    - Run an open-source pre-trained deepfake image/face classifier (from HuggingFace) on cropped faces.
    - Build a simple **Streamlit** app where a user uploads an image and gets a Real vs. Fake confidence score.
    - *Milestone:* Working image deepfake detector web app.
- **Week 3 — Video Analysis & Model Comparison (Tinker Twist)**
    - Extend the pipeline to short videos: sample N frames, run face detection + classification on each, and aggregate scores across time.
    - Test on a small public benchmark subset (e.g., FaceForensics++ samples or Celeb-DF) and visualize where the model succeeds or fails.
    - *Milestone:* Video-ready detector + accuracy/confusion matrix report.
- **Week 4 — Polish, Deploy & Demo**
    - Deploy your app to **HuggingFace Spaces** or **Streamlit Cloud** (free!).
    - Write a clear README explaining the pipeline and record your 2-minute demo video.

---

### 📚 Learning & Implementation Resources

- **Deep Learning Basics (Beginner-Friendly):** 3Blue1Brown — Neural Networks · PyTorch 60-Minute Blitz
- **Pre-Trained Models & Hosting:** HuggingFace Transformers Docs · Streamlit Quickstart
- **Face Extraction:** MediaPipe Face Detector (Python)
- **Datasets (Small Samples):** Kaggle Deepfake Detection Datasets

---

### 📦 Deliverables

- [ ]  End-to-end face-extraction + Real/Fake classification pipeline (image + short video)
- [ ]  Deployed Streamlit / HuggingFace Spaces web app
- [ ]  GitHub repo with accuracy notes + 2-minute demo video

---

## Contributor Proposal: Prem Dattatray Wanjol (@premdw-debug)

**Tinkering Lab, IIT Roorkee** | 4-week project | Contributor: Prem Dattatray Wanjol (GitHub: `premdw-debug`)

> This is the initial README with the proposed methodology. It is not the final version and will be updated as the work progresses.

### 1. Overview

DEEPGUARD AI is a web application that accepts an image or a short video, finds the human faces in it, and asks a pretrained deepfake classifier whether each face looks real or AI-manipulated. It reports a **model assessment**, not proof. The result for a video combines the results of many sampled frames.

### 2. Problem statement

AI-generated and manipulated faces are increasingly hard to spot by eye. The goal is to build a working, honest detector pipeline: face detection, pretrained classification, clear score reporting, and a measured evaluation of how well it actually performs.

### 3. Objectives

1. Image upload and analysis.
2. Video upload with frame sampling and frame-level analysis.
3. Automatic face detection and cropping.
4. Classification with pretrained models (no fake or hard-coded predictions).
5. Video-level score aggregation with a documented method.
6. Measured evaluation on a public benchmark subset (accuracy, precision, recall, F1, confusion matrix, ROC-AUC where suitable).
7. A Streamlit interface and a deployment-ready repository.

### 4. Proposed methodology

```
Upload -> Input validation -> Image / video processing -> Face detection
      -> Face crop + preprocessing -> Pretrained classifier -> Score + verdict band
      -> (video) Frame score aggregation -> Visualisation + downloadable report
```

| Stage | Approach |
|---|---|
| Validation | File type, size and video-duration limits; corrupted files are rejected with a clear message. |
| Face detection | MediaPipe BlazeFace, with an OpenCV Haar cascade as fallback. Padding is configurable and boxes are clipped to the image. Detection only finds *where* a face is; it says nothing about whether it is fake. |
| Classification | Two pretrained Vision Transformer (ViT-base, 224x224) classifiers from Hugging Face, so their outputs can be compared. |
| Label mapping | Real/fake output indices are resolved by **label name** from each model's config, never assumed. |
| Scores | Raw softmax scores. They are **not calibrated probabilities**. The wording bands (Real-looking / Inconclusive / AI-manipulated) are provisional until tuned on labelled data. |
| Video | Sample frames with OpenCV at a configurable interval and cap, detect and classify faces per frame, keep per-face and per-frame records, then aggregate (mean, median, share of frames above a threshold) and document the limits of the chosen method. |
| Evaluation | A small, legally accessible public benchmark subset (FaceForensics++, Celeb-DF or a suitable public dataset; licences will be checked first). Splits will avoid leakage across duplicate frames and related videos. |

### 5. Models

| Role | Model | Architecture | Licence |
|---|---|---|---|
| Primary | `prithivMLmods/Deep-Fake-Detector-v2-Model` | ViT-base, 224x224 | Apache-2.0 |
| Secondary | `dima806/deepfake_vs_real_image_detection` | ViT-base, 224x224 | Apache-2.0 |

Both are pinned to the exact Hugging Face revisions whose configuration files were inspected. Accuracy figures on their model cards come from the authors' own datasets and are not claimed here.

### 6. Current status

The pipeline described above is implemented and tested in this branch. Full setup, usage, evaluation results and limitations are in [PROJECT_README.md](PROJECT_README.md); the evaluation procedure is in [docs/evaluation.md](docs/evaluation.md).

Done:
- Face detection and cropping (MediaPipe BlazeFace with an OpenCV Haar fallback).
- Two pretrained ViT classifiers with name-based label mapping; real inference verified on Apple Silicon (MPS).
- Streamlit app: image analysis, video analysis (frame sampling, median aggregation, timeline), model-performance page and downloadable reports.
- Benchmark evaluation of both models on two public datasets, with a data-leakage guard.
- Automated tests (pytest).

Measured results (fixed threshold 0.5, positive class = fake; details and caveats in PROJECT_README.md):
- hardfakevsrealfaces (StyleGAN2 vs Unsplash faces): primary 72.9% accuracy, ROC-AUC 0.838; secondary 30.2%, ROC-AUC 0.227.
- Sowaiba01/Deepfake (InsightFace face-swaps): primary 52.4%, ROC-AUC 0.536; secondary 49.8%, ROC-AUC 0.494.
- Both models generalise poorly outside their training data, so a score is weak evidence, never proof.

Not done yet:
- Public deployment (preparation notes in docs/deployment.md).
- Demo video and presentation.

### 7. Four-week plan

| Week | Focus |
|---|---|
| 1 | Python, OpenCV and PyTorch basics; face detection and cropping. |
| 2 | Pretrained model inference and the image MVP with a Streamlit interface. |
| 3 | Video frame sampling, aggregation, benchmark evaluation. |
| 4 | Polish, testing, documentation, deployment and demo. |

### 8. Technology stack

Python 3.12, PyTorch, Hugging Face Transformers, OpenCV, MediaPipe, NumPy, Pillow, Streamlit, Plotly, Matplotlib, Pandas, scikit-learn, pytest.

### 9. Limitations and responsible use

This application provides an AI-based assessment of media authenticity. Its predictions may be incorrect and should not be treated as definitive proof that media is real or manipulated.

Detectors like these can fail on generation methods they have not seen, compressed or low-resolution media, lighting changes, unusual face angles, and data unlike their training set. Uploaded media is processed in memory and is not stored. Only analyse media you own or have permission to analyse.

### 10. Acknowledgements

Model authors on Hugging Face, and the MediaPipe, OpenCV, PyTorch, Transformers and Streamlit projects. This is a student project under the Tinkering Lab, IIT Roorkee programme and is not an official product of the lab or the institute.
